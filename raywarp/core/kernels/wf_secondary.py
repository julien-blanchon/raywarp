"""Wavefront Stage 3 secondary kernels in independent Warp modules (`module="unique"`).

- `make_resolve_budget`: shadow-budget ratio blends and far-field visibility shares
- `make_shade_reflection`: glossy/clearcoat reflection shading with single-pass height/distance fog
- `make_shade_layer`: iterative translucent/refractive layer shading with lean/budgeted split
"""

from __future__ import annotations

import functools

import warp as wp

from raywarp.core.kernels import ambient, first_hit, layer, reflections, surface
from raywarp.core.kernels.abi import toggles
from raywarp.core.kernels.abi.rays import FLEX_HIT, casts_shadow, instance_pose, offset_floor, ray_offset
from raywarp.core.kernels.abi.structs import Cameras, EnvironmentArrays, OutputArrays
from raywarp.core.kernels.abi.tables import batched1d, emission_radiance, exposure_at
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import (
  AOV_TRANSPARENT_EPS,
  BUDGET_MODE_CASTER,
  CL_FLAG_UNCULLED,
  FLAG_SHIFT,
  LAYER_FLAG_WRITE_OBS,
  SH_FLAG_DIRECT,
  SH_FLAG_INDIRECT,
  SH_FLAG_SOFT,
  SH_FLAG_TINTED,
  SH_FLAG_TRANSLUCENT,
  WAVEFRONT_FAST_FEATURES,
  WAVEFRONT_FEATURES,
  WF_MODULE_OPTIONS,
  WORLD_MASK,
  BudgetQueue,
  ClosestBatch,
  LayerQueue,
  ReflectQueue,
  ShadowBatch,
  WavefrontChunk,
  WavefrontGeo,
  _add_direct_radiance,
  _apply_jitter,
  _apply_rolling_shutter,
  _in_solid_rt,
  _pack_wf,
  _push_closest_ray,
  _push_layer_ray,
  _push_reflect_ray,
  _scatter_soft_shadow_hit,
  _wf_blend_smooth,
  _wf_medium_priority,
  _wf_smooth_exit_normal,
  _wf_track_inside,
  decode_vis_hit,
  fast_div,
  load_vis_raw,
  make_camera_dispatch,
  make_direct_shapers,
  make_fast_hit_direct_shaper,
  vis_gi,
  vis_t,
  wf_atomic_add_vec3,
  wf_kernel_options,
  write_primary_surface_aovs,
)
from raywarp.core.post.grading import color
from raywarp.core.post.temporal.left import make_mark_image, make_mark_mirrored
from raywarp.core.shade.environment.background import make_background
from raywarp.core.shade.environment.fog import fog_exposure, height_fog_amount
from raywarp.core.shade.lights import linking
from raywarp.core.shade.lights import visible as visible_lights
from raywarp.core.shade.lights.punctual import Lights
from raywarp.core.shade.materials import material
from raywarp.core.shade.materials.evaluate import make_eval_surface
from raywarp.core.shade.materials.material import LayeredMaterials
from raywarp.core.shade.materials.octahedral import unpack_unit
from raywarp.core.shade.shadows import budget as shadow_budget
from raywarp.core.trace.accel.instances import pose_column
from raywarp.core.trace.optix.device import trace as rt_trace
from raywarp.core.trace.rays import camera, primary

wp.set_module_options(dict(WF_MODULE_OPTIONS))


@functools.cache
def make_resolve_budget() -> wp.Kernel:
  """Stage 3A resolve kernel for shadow-budget ratio blends and far-field visibility shares."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def resolve_budget(
    # In:
    bq: BudgetQueue,
    stride: int,
    start_offset: int,
    # Out:
    sq: ShadowBatch,
  ):
    """Resolves `BudgetQueue` items from `sq.budget_vis` into `sq.accum_hdr` (grid-stride)."""
    n = wp.min(bq.count[0], bq.capacity)
    step = wp.max(stride, 1)
    bi = start_offset + wp.tid()
    while bi < n:
      mf = bq.mode_flags[bi]
      mode = mf & wp.static(WORLD_MASK)
      aov_flags = (mf >> wp.static(FLAG_SHIFT)) & 0xFF
      dst = bq.dst_slot[bi]
      layer_scale = bq.layer_scale[bi]
      if mode == wp.static(BUDGET_MODE_CASTER):
        total = bq.total[bi]
        casters = bq.casters[bi]
        traced = bq.traced[bi]
        lit_traced = sq.budget_vis[2 * bi]
        lit_next = sq.budget_vis[2 * bi + 1]
        shaded = shadow_budget.ratio_estimate(total, casters, traced, lit_traced)
        next_y = bq.next_y[bi]
        weakest_y = bq.weakest_y[bi]
        if next_y > 0.0:
          margin = wp.clamp((weakest_y - next_y) / wp.max(weakest_y, 1.0e-30), 0.0, 1.0)
          shaded_more = shadow_budget.ratio_estimate(total, casters, traced + bq.next_c[bi], lit_traced + lit_next)
          shaded = shaded_more + (shaded - shaded_more) * margin
        wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(shaded, layer_scale))
        if (aov_flags & wp.static(SH_FLAG_DIRECT)) != 0:
          wf_atomic_add_vec3(sq.accum_direct, dst, wp.cw_mul(shaded, layer_scale))
      else:
        unshadowed_total = bq.total[bi]
        rem = bq.casters[bi]
        lit_traced = sq.budget_vis[2 * bi]
        shaded_now = bq.traced[bi] + lit_traced
        contrib = lit_traced + rem * shadow_budget.visible_share(shaded_now, unshadowed_total)
        wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(contrib, layer_scale))
        if (aov_flags & wp.static(SH_FLAG_DIRECT)) != 0:
          wf_atomic_add_vec3(sq.accum_direct, dst, wp.cw_mul(contrib, layer_scale))
      bi += step

  return resolve_budget


@wp.func
def _pixel_of_sample(cams: Cameras, out: OutputArrays, chunk: WavefrontChunk, worldid: int, dst: int) -> camera.Pixel:
  """The pixel that sample `dst` of the chunk belongs to."""
  spp2 = chunk.spp * chunk.spp
  pix_idx = fast_div(dst, spp2, chunk.spp2_mul, chunk.spp2_shift) if spp2 > 1 else dst
  if chunk.chunk_worlds <= 1:
    w_local = 0
    local_ray = pix_idx
  else:
    w_local = fast_div(pix_idx, chunk.chunk_nray, chunk.chunk_nray_mul, chunk.chunk_nray_shift)
    local_ray = pix_idx - w_local * chunk.chunk_nray
  _world, rayid = camera.launch_ids(cams, chunk.nunit, chunk.world_offset + w_local, chunk.ray_offset + local_ray)
  return camera.setup_pixel(cams, out, True, worldid, rayid)


@functools.cache
def _make_shade_reflection(*, fast: bool) -> wp.Kernel:  # noqa: C901, PLR0915 (Stage 3B reflection kernel factory)
  """Unified Stage 3B reflection shading kernel factory (`fast=True`: lean opaque no-fog PBR at
  128 regs; `fast=False`: full fog, translucency, light panels)."""
  f = WAVEFRONT_FAST_FEATURES if fast else WAVEFRONT_FEATURES
  eval_surface = make_eval_surface(f, surface_ext=not fast)
  shading_lobes = material.lobes_of(f)
  hit_ambient = ambient.make_hit_ambient(f)
  relative_emission = material.make_relative_emission(f)
  panel_emissive = None if fast else reflections._make_panel_emissive(f)
  if fast:
    shade_hit_direct = make_fast_hit_direct_shaper()
  else:
    _lean, _budgeted, shade_hit_direct = make_direct_shapers()
  mark_mirrored = make_mark_mirrored(
    instance_pose(compact=f.compact_poses, bound=f.bound), pose_column(compact=f.compact_poses, bound=f.bound)
  )
  k_name = "shade_reflection_fast" if fast else "shade_reflection"
  max_regs = 128 if fast else None

  @wp.kernel(name=k_name, **wf_kernel_options(max_registers=max_regs))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade_reflection(  # noqa: C901, PLR0915 (single Stage 3B reflection shading kernel)
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    chunk: WavefrontChunk,
    rq: ReflectQueue,
    cb: ClosestBatch,
    stride: int,
    start_offset: int,
    # Out:
    out: OutputArrays,
    sq: ShadowBatch,
  ):
    """Shades glossy/clearcoat reflection hits and emits sun shadows into `sq` (grid-stride)."""
    n = wp.min(rq.count[0], rq.capacity)
    step = wp.max(stride, 1)
    i = start_offset + wp.tid()
    while i < n:
      wf = rq.world_flags[i]
      worldid = wf & wp.static(WORLD_MASK)
      aov_flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
      dst = rq.dst_slot[i]
      weight = rq.weight[i]
      unoccluded = rq.unoccluded[i]

      r0 = cb.ray0[i]
      origin = wp.vec3(r0[0], r0[1], r0[2])
      direction = cb.direction[i]
      hit = decode_vis_hit(geo, mats, cb.vis, worldid, i, origin, direction)
      if hit.instance_id == -1:
        miss_rad = unoccluded
        contrib = wp.cw_mul(miss_rad, weight)
        wf_atomic_add_vec3(sq.accum_hdr, dst, contrib)
        if (aov_flags & wp.static(SH_FLAG_INDIRECT)) != 0:
          wf_atomic_add_vec3(sq.accum_indirect, dst, contrib)
      else:
        cs = rq.cone_spread[i]
        footprint = cs[0]
        spread = cs[1]
        q = origin + direction * hit.dist
        if out.table.left != wp.uint64(0):
          pix = _pixel_of_sample(cams, out, chunk, worldid, dst)
          adr = camera.buffer_index(pix)
          mark_mirrored(geo, cams, out, worldid, pix.camid, adr, hit.instance_id, q, origin, direction, footprint, hit.dist)
        cone = footprint + spread * hit.dist
        surf, n_hit = eval_surface(geo, mats, worldid, hit, q, direction, cone)
        view = -direction
        nov = wp.max(wp.dot(n_hit, view), 1.0e-4)
        lobes = shading_lobes(env.dfg_lut, surf, nov)
        amb_rad, sky_seen, probe_irrad = hit_ambient(env, worldid, lobes, surf, q, n_hit, view, nov, spread)
        sun = reflections.sun_visibility(sky_seen)
        exposure = exposure_at(env.exposure, worldid)
        p = env.params
        head = wp.vec3(0.0)
        if (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0:
          head = p.headlight_color * (p.headlight_intensity / exposure)

        headlight_dir = unpack_unit(rq.head_packed[i])
        ss = rq.seed_stream[i]
        pixel_seed = ss[0]
        stream = ss[1]

        shadow_scale = weight
        fog_on = False
        fog_t = float(1.0)
        if wp.static(not fast):
          # Single fog transmittance evaluation (distance and exponential height fog).
          if (geo.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0 and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0:
            op = wp.clamp(surf.alpha, 0.0, 1.0)
            if op < 1.0 and not surf.specular_only:
              shadow_scale = shadow_scale * op
          fog_on = (p.rt.flags & wp.static(toggles.FOG)) != 0 and (env.bits2 & wp.static(toggles.FOG)) != 0
          if fog_on:
            fog_t = 1.0 - height_fog_amount(
              batched1d(env.fog_range, worldid),
              chunk.fog_height_falloff,
              chunk.fog_base_height,
              origin,
              direction,
              hit.dist,
            )
            shadow_scale = shadow_scale * fog_t

        direct_imm = shade_hit_direct(
          geo,
          lit,
          sq,
          chunk.shadow_light_idx,
          worldid,
          lobes,
          q,
          n_hit,
          surf.origin,
          view,
          nov,
          pixel_seed,
          stream,
          sun,
          headlight_dir,
          head,
          shadow_scale,
          dst,
          aov_flags,
          spread,
        )
        if wp.static(fast):
          emissive = surf.emissive
        else:
          src_normal = unpack_unit(rq.normal_packed[i])
          emissive = panel_emissive(geo, mats, lit, worldid, hit.instance_id, origin, src_normal, surf.emissive)  # pyrefly: ignore[not-callable]
        if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
          emissive = surface.coat_emission(lobes, emissive)
        rel = relative_emission(p.relative_emission, surf)
        radiance = direct_imm + amb_rad + emission_radiance(emissive, exposure, rel)
        if wp.static(not fast):
          if (geo.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0 and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0:
            radiance = reflections._blend_translucent_hit(
              radiance,
              unoccluded,
              probe_irrad,
              sky_seen,
              lobes,
              surf.alpha,
              surf.base_color,
              surf.specular_only,
              True,
            )
          if fog_on:
            fog_col = batched1d(env.fog_color, worldid) / fog_exposure(env, worldid, exposure)
            radiance = radiance * fog_t + fog_col * (1.0 - fog_t)
        contrib = wp.cw_mul(radiance, weight)
        wf_atomic_add_vec3(sq.accum_hdr, dst, contrib)
        if (aov_flags & wp.static(SH_FLAG_INDIRECT)) != 0:
          wf_atomic_add_vec3(sq.accum_indirect, dst, contrib)
      i += step

  return shade_reflection


def make_shade_reflection_fast() -> wp.Kernel:
  """Lean Stage 3B reflection shading kernel for standard opaque no-fog PBR scenes (`Materials`,
  `WAVEFRONT_FAST_FEATURES`, punctual + headlight direct lighting only, grid-stride)."""
  return _make_shade_reflection(fast=True)


def make_shade_reflection() -> wp.Kernel:
  """Stage 3B reflection shading kernel: shades hits from `ReflectQueue` + `ClosestBatch.vis`
  with single-pass distance/height fog evaluation (grid-stride)."""
  return _make_shade_reflection(fast=False)


def _build_shade_layer() -> wp.Kernel:  # noqa: C901, PLR0915 (Stage 3C unified factory)
  """Builds the unified Stage 3C translucent layer shading kernel (grid-stride, handling both
  non-budgeted and top-K budgeted shadows via runtime `geo.rt.budget > 0`)."""
  f = WAVEFRONT_FEATURES
  eval_surface = make_eval_surface(f)
  shading_lobes = material.lobes_of(f)
  deferred_indirect = surface.make_deferred_indirect(f, traced=True)
  diffuse_ambient = ambient.make_diffuse_ambient(f)
  cover_fn = layer.make_coverage(f, fold=True)
  bg_fn = make_background(f)
  pose_fn = instance_pose(compact=f.compact_poses, bound=f.bound)
  mark_image = make_mark_image(pose_fn, pose_column(compact=f.compact_poses, bound=f.bound))
  relative_emission = material.make_relative_emission(f)
  write_hit = first_hit.make_write_hit(f)
  eval_primary_ray, _eval_pixel_cone = make_camera_dispatch()
  shade_direct_lean, shade_direct_budgeted, _shade_hit = make_direct_shapers()

  @wp.kernel(name="shade_layer", **wf_kernel_options(max_registers=None))
  @concrete(geo=WavefrontGeo, mats=LayeredMaterials)
  def shade_layer(  # noqa: C901, PLR0915  # full translucent layer step
    # Model:
    geo: WavefrontGeo,
    mats: LayeredMaterials,
    lit: Lights,
    cams: Cameras,
    env: EnvironmentArrays,
    # In:
    chunk: WavefrontChunk,
    lq_in: LayerQueue,
    cb_in: ClosestBatch,
    stride: int,
    shadow_light_idx: wp.array1d[wp.int32],
    is_last_iter: int,
    start_offset: int,
    # Out:
    out: OutputArrays,
    sq: ShadowBatch,
    rq: ReflectQueue,
    refl_cb: ClosestBatch,
    lq_out: LayerQueue,
    cb_out: ClosestBatch,
    bq: BudgetQueue,
  ):
    """Shades translucent layers behind the first surface (grid-stride)."""
    n = wp.min(lq_in.count[0], lq_in.capacity)
    step = wp.max(stride, 1)
    i = start_offset + wp.tid()
    while i < n:
      wf = lq_in.world_flags[i]
      worldid = wf & wp.static(WORLD_MASK)
      write_obs = ((wf >> wp.static(FLAG_SHIFT)) & wp.static(LAYER_FLAG_WRITE_OBS)) != 0
      dst = lq_in.dst_slot[i]
      origin = lq_in.origin[i]
      direction = lq_in.direction[i]
      max_dist = lq_in.max_dist[i]
      travelled = lq_in.travelled[i]
      throughput = lq_in.throughput[i]
      tint = lq_in.tint[i]
      cs = lq_in.cone_spread[i]
      footprint = cs[0]
      spread = cs[1]
      headlight_dir = unpack_unit(lq_in.head_packed[i])
      ss = lq_in.seed_stream[i]
      pixel_seed = ss[0]
      stream = ss[1]
      inside = lq_in.inside[i]
      layers_done = lq_in.layers_counted[i]
      medium = lq_in.medium[i]
      p = env.params

      remaining = wp.where(layers_done == p.max_layers, 0.0, max_dist - travelled)
      hit = decode_vis_hit(geo, mats, cb_in.vis, worldid, i, origin, direction)
      done = False

      behind = wp.where(hit.instance_id == -1, remaining, hit.dist)
      if (lit.bits & wp.static(toggles.SCENE_VISIBLE_LIGHTS)) != 0 and lit.nvisible > 0:
        s_res = visible_lights.closest(lit.lights, lit.visible, lit.nvisible, worldid, origin, direction, behind)
        if s_res[3] > 0.0:
          light_rad = wp.vec3(s_res[0], s_res[1], s_res[2])
          if (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
            wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(light_rad, tint) * throughput)
          else:
            wf_atomic_add_vec3(sq.accum_hdr, dst, light_rad * throughput)
          done = True

      if not done and hit.instance_id == -1:
        handled_solid = False
        if remaining == 0.0 and inside >= 0 and (geo.bits2 & wp.static(toggles.GLASS_SHAPES)) != 0:
          if _in_solid_rt(geo, mats.instance_optics, inside):
            _fill, ahead, _probes, _sky = diffuse_ambient(env, worldid, origin, direction, direction, 1.0)
            wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(ahead, tint) * throughput)
            handled_solid = True
        if not handled_solid:
          bg = bg_fn(env, p, worldid, direction, spread, True)
          if (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
            wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(bg, tint) * throughput)
          else:
            wf_atomic_add_vec3(sq.accum_hdr, dst, bg * throughput)
        done = True

      if not done:
        point = origin + direction * hit.dist
        if out.table.left != wp.uint64(0):
          pix = _pixel_of_sample(cams, out, chunk, worldid, dst)
          width = footprint + spread * (travelled + hit.dist)
          adr = camera.buffer_index(pix)
          mark_image(geo, cams, out, worldid, pix.camid, adr, hit.instance_id, point, wp.vec3(0.0), width)
        prio = _wf_medium_priority(geo, mats, worldid, hit.instance_id)
        is_solid_exit = (
          (mats.bits & wp.static(toggles.CLASS_GLASS)) != 0
          and (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0
          and (p.rt.flags & wp.static(toggles.TRANSPARENCY)) != 0
          and (geo.bits2 & wp.static(toggles.TRANSPARENCY)) != 0
          and hit.instance_id >= 0
          and hit.instance_id != wp.static(FLEX_HIT)
          and layer.leaves_solid(mats.instance_optics, hit.instance_id, hit.normal, direction)
        )
        if is_solid_exit:
          _epos, emat = pose_fn(geo, worldid, hit.instance_id)
          exit_normal = _wf_smooth_exit_normal(mats, hit, emat)
          exit_out = -exit_normal
          exit_cov_n = wp.where(wp.dot(exit_out, hit.normal) > 0.0 and wp.dot(exit_out, direction) > 0.0, exit_out, hit.normal)
          cover = layer.exit_solid_coverage(
            geo,
            mats.material_specular_roughness,
            mats.instance_optics,
            worldid,
            hit.instance_id,
            hit.instance_id,
            exit_cov_n,
            direction,
            layer.exit_medium_ior(medium, hit.instance_id),
          )
          _layer_scale, next_t, next_tint, next_dir, next_spread, counted, next_medium = _wf_blend_smooth(
            mats.instance_optics,
            mats.bits,
            p.rt.flags,
            geo.bits2,
            throughput,
            tint,
            cover,
            direction,
            hit,
            spread,
            medium,
            prio,
            exit_normal,
          )
        else:
          cone = footprint + spread * (travelled + hit.dist)
          surf, normal = eval_surface(geo, mats, worldid, hit, point, direction, cone)
          cover = cover_fn(geo, env, surf, normal, direction, hit)
          if write_obs and (cover.specular_only or cover.opacity > wp.static(AOV_TRANSPARENT_EPS)):
            opix = _pixel_of_sample(cams, out, chunk, worldid, dst)
            if opix.camid != -1:
              opix = _apply_rolling_shutter(opix, chunk.prev_camera, chunk.prev_count, worldid)
              opix = _apply_jitter(opix, chunk.jitter, worldid)
              obs_org, obs_dir, _obs_max, obs_axis = eval_primary_ray(cams, chunk.cam_model, opix, 1, 0, 0)
              obs_hit = hit
              obs_hit.dist = travelled + hit.dist
              obs_adr = camera.buffer_index(opix)
              primary.write_geometry(out, worldid, opix, obs_hit, obs_axis)
              write_hit(geo, out, worldid, obs_adr, obs_hit, obs_org, obs_dir)
              rel_obs = relative_emission(p.relative_emission, surf)
              em_obs = emission_radiance(surf.emissive, exposure_at(env.exposure, worldid), rel_obs)
              write_primary_surface_aovs(out, worldid, obs_adr, cover.base_color, normal, surf, em_obs)
            write_obs = False

          layer_scale, next_t, next_tint, next_dir, next_spread, counted, next_medium = _wf_blend_smooth(
            mats.instance_optics,
            mats.bits,
            p.rt.flags,
            geo.bits2,
            throughput,
            tint,
            cover,
            direction,
            hit,
            spread,
            medium,
            prio,
            normal,
          )

          if wp.length_sq(layer_scale) > 0.0:
            is_unlit = (geo.rt.flags & wp.static(toggles.UNLIT)) != 0
            if is_unlit:
              unlit_rad = surface.shade_unlit(
                geo,
                lit,
                env,
                p,
                worldid,
                mats,
                surf,
                point,
                normal,
                -direction,
                cone,
                spread,
                headlight_dir,
                pixel_seed,
                stream,
              )
              wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(unlit_rad, layer_scale))
            else:
              view = -direction
              nov = wp.max(wp.dot(normal, view), 1.0e-4)
              lobes = shading_lobes(env.dfg_lut, surf, nov)
              world_exp = exposure_at(env.exposure, worldid)
              emissive_val = surf.emissive
              if (lobes.bits & wp.static(toggles.CLASS_LAYERS)) != 0:
                emissive_val = surface.coat_emission(lobes, emissive_val)
              rel = relative_emission(p.relative_emission, surf)
              emitted = emission_radiance(emissive_val, world_exp, rel)
              (
                indirect_env,
                base_w,
                base_dir,
                base_spread,
                base_unoccluded,
                base_weight,
                coat_w,
                coat_dir,
                coat_normal,
                coat_spread,
                coat_unoccluded,
                coat_weight,
              ) = deferred_indirect(env, p, worldid, lobes, surf, point, normal, view, nov, spread)
              head = wp.vec3(0.0)
              if (geo.rt.flags & wp.static(toggles.HEADLIGHT)) != 0:
                head = p.headlight_color * (p.headlight_intensity / world_exp)
              if geo.rt.budget > 0:
                direct_imm = shade_direct_budgeted(
                  geo,
                  lit,
                  sq,
                  bq,
                  shadow_light_idx,
                  worldid,
                  lobes,
                  point,
                  normal,
                  surf.origin,
                  view,
                  nov,
                  pixel_seed,
                  stream,
                  headlight_dir,
                  head,
                  layer_scale,
                  dst,
                  0,
                )
              else:
                direct_imm = shade_direct_lean(
                  geo,
                  lit,
                  sq,
                  bq,
                  shadow_light_idx,
                  worldid,
                  lobes,
                  point,
                  normal,
                  surf.origin,
                  view,
                  nov,
                  pixel_seed,
                  stream,
                  headlight_dir,
                  head,
                  layer_scale,
                  dst,
                  0,
                  0,
                )
              wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(emitted + indirect_env + direct_imm, layer_scale))
              if base_w > 0.0:
                w_base = wp.cw_mul(base_weight, layer_scale)
                if wp.length_sq(w_base) > 0.0:
                  _push_reflect_ray(
                    rq,
                    refl_cb,
                    surf.origin,
                    base_dir,
                    w_base,
                    base_unoccluded,
                    cone,
                    base_spread,
                    worldid,
                    0,
                    dst,
                    normal,
                    headlight_dir,
                    pixel_seed,
                    stream + 1,
                  )
              if coat_w > 0.0:
                w_coat = wp.cw_mul(coat_weight, layer_scale)
                if wp.length_sq(w_coat) > 0.0:
                  _push_reflect_ray(
                    rq,
                    refl_cb,
                    surf.origin,
                    coat_dir,
                    w_coat,
                    coat_unoccluded,
                    cone,
                    coat_spread,
                    worldid,
                    0,
                    dst,
                    coat_normal,
                    headlight_dir,
                    pixel_seed,
                    stream + 2,
                  )

        if not layer.throughput_below_min(next_t, next_tint):
          if is_last_iter != 0:
            bg_fb = bg_fn(env, p, worldid, next_dir, next_spread, True)
            if (geo.bits2 & wp.static(toggles.SURF_TRANSMISSIVE)) != 0:
              wf_atomic_add_vec3(sq.accum_hdr, dst, wp.cw_mul(bg_fb, next_tint) * next_t)
            else:
              wf_atomic_add_vec3(sq.accum_hdr, dst, bg_fb * next_t)
          else:
            next_layers = layers_done + counted
            next_travelled = travelled + hit.dist
            offset_sign = wp.where(wp.dot(next_dir, hit.normal) >= 0.0, 1.0, -1.0)
            next_origin = point + hit.normal * (offset_sign * ray_offset(point, offset_floor(geo, hit.instance_id)))
            next_inside = _wf_track_inside(geo, worldid, inside, hit, next_dir, next_medium)
            next_rem = wp.where(next_layers == p.max_layers, 0.0, max_dist - next_travelled)
            next_flags = wp.where(write_obs, wp.static(LAYER_FLAG_WRITE_OBS), 0)
            _push_layer_ray(
              lq_out,
              cb_out,
              next_origin,
              next_dir,
              max_dist,
              next_travelled,
              next_rem,
              next_t,
              next_tint,
              footprint,
              next_spread,
              headlight_dir,
              pixel_seed,
              stream,
              worldid,
              dst,
              next_inside,
              next_layers,
              next_medium,
              next_flags,
            )
      i += step

  return shade_layer


@functools.cache
def make_shade_layer() -> wp.Kernel:
  """Stage 3C unified translucent layer shading kernel (supports both non-budgeted and top-K
  budgeted shadow paths at runtime, eliminating the duplicate `shade_layer_budgeted` module)."""
  return _build_shade_layer()


# ---------------------------------------------------------------------------
# 64-bit UsdLux `shadowLink` Batched Closest-Hit Walk (zero ThinLaunchParams changes)
# ---------------------------------------------------------------------------


@wp.struct
class LinkedShadowState:
  """Per-ray walk state for 64-bit `shadowLink` filtering via `ClosestBatch`."""

  origin: wp.array1d[wp.vec3]
  direction: wp.array1d[wp.vec3]
  remaining: wp.array1d[wp.float32]
  vis: wp.array1d[wp.vec3]
  active: wp.array1d[wp.int32]
  last_inst: wp.array1d[wp.vec2i]


@functools.cache
def make_linked_shadow_init() -> wp.Kernel:
  """Copies active `ShadowBatch` rays into `LinkedShadowState` + `ClosestBatch`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def linked_shadow_init(
    # In:
    sq: ShadowBatch,
    stride: int,
    # Out:
    st: LinkedShadowState,
    cb: ClosestBatch,
  ):
    """Initializes `LinkedShadowState` and queues the first closest-hit pass (grid-stride)."""
    n = wp.min(sq.count[0], sq.capacity)
    if wp.tid() == 0:
      cb.count[0] = n
    step = wp.max(stride, 1)
    i = wp.tid()
    while i < n:
      r0 = sq.ray0[i]
      max_d = r0[3]
      if max_d > 0.0:
        org = wp.vec3(r0[0], r0[1], r0[2])
        d = unpack_unit(wp.cast(sq.meta[i][2], wp.uint32))
        worldid = sq.meta[i][0] & wp.static(WORLD_MASK)
        st.origin[i] = org
        st.direction[i] = d
        st.remaining[i] = max_d
        st.vis[i] = wp.vec3(1.0)
        st.active[i] = 1
        st.last_inst[i] = wp.vec2i(-1, -1)
        _push_closest_ray(cb, i, org, d, max_d, _pack_wf(worldid, wp.static(CL_FLAG_UNCULLED)), -1)
      else:
        st.active[i] = 0
        cb.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      i += step

  return linked_shadow_init


@functools.cache
def make_linked_shadow_emit() -> wp.Kernel:
  """Re-emits surviving active `LinkedShadowState` rays into `ClosestBatch`."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  def linked_shadow_emit(
    # In:
    sq: ShadowBatch,
    st: LinkedShadowState,
    stride: int,
    # Out:
    cb: ClosestBatch,
  ):
    """Pushes active linked-shadow continuation rays into `cb` (inactive get `max_dist = -1`)."""
    n = wp.min(sq.count[0], sq.capacity)
    step = wp.max(stride, 1)
    i = wp.tid()
    while i < n:
      if st.active[i] != 0 and st.remaining[i] > 0.0:
        worldid = sq.meta[i][0] & wp.static(WORLD_MASK)
        _push_closest_ray(
          cb, i, st.origin[i], st.direction[i], st.remaining[i], _pack_wf(worldid, wp.static(CL_FLAG_UNCULLED)), -1
        )
      else:
        cb.ray0[i] = wp.vec4(0.0, 0.0, 0.0, -1.0)
      i += step

  return linked_shadow_emit


@functools.cache
def make_linked_shadow_step() -> wp.Kernel:  # noqa: C901, PLR0915 (64-bit shadowLink closest-hit walk)
  """Steps active linked-shadow rays past unlinked occluders or scatters unoccluded radiance."""

  @wp.kernel(**wf_kernel_options(max_registers=64))
  @concrete(geo=WavefrontGeo)
  def linked_shadow_step(  # noqa: C901, PLR0915 (64-bit shadowLink + NO_SHADOW + translucent pass-through)
    # Model:
    geo: WavefrontGeo,
    lit: Lights,
    # In:
    cb: ClosestBatch,
    shadow_light_idx: wp.array1d[wp.int32],
    stride: int,
    final_step: int,
    # Out:
    st: LinkedShadowState,
    sq: ShadowBatch,
  ):
    """Filters `cb.vis` hits against `linking.shadow_linked` and scatters surviving visibility."""
    n = wp.min(sq.count[0], sq.capacity)
    step = wp.max(stride, 1)
    i = wp.tid()
    while i < n:
      if st.active[i] != 0:
        meta = sq.meta[i]
        wf = meta[0]
        flags = (wf >> wp.static(FLAG_SHIFT)) & 0xFF
        dst = meta[1]
        v_hit = load_vis_raw(cb.vis, i)
        gi = vis_gi(v_hit)
        if gi == -1:
          vis_fin = st.vis[i]
          if (flags & wp.static(SH_FLAG_SOFT)) != 0:
            _scatter_soft_shadow_hit(sq, i, sq.weight[i], vis_fin, -1.0)
          contrib = wp.cw_mul(sq.weight[i], vis_fin)
          if wp.length_sq(contrib) > 0.0:
            _add_direct_radiance(sq, dst, contrib, flags)
          st.active[i] = 0
        else:
          t_hit = vis_t(v_hit)
          li = shadow_light_idx[i] if i < shadow_light_idx.shape[0] else -1
          linked = True
          if gi >= 0 and gi < wp.static(rt_trace.FLEX_INSTANCE):
            if gi < geo.instance_twosided.shape[0] and not casts_shadow(geo, gi):
              linked = False
            elif li >= 0 and lit.links.shape[0] > 0:
              linked = linking.shadow_linked(lit.links[0], li, gi)
          if not linked:
            d = st.direction[i]
            hit_p = st.origin[i] + d * t_hit
            eps = ray_offset(hit_p, offset_floor(geo, gi))
            rem = st.remaining[i] - (t_hit + eps)
            if rem <= 0.0 or final_step != 0:
              vis_fin = st.vis[i]
              if (flags & wp.static(SH_FLAG_SOFT)) != 0:
                _scatter_soft_shadow_hit(sq, i, sq.weight[i], vis_fin, -1.0)
              contrib = wp.cw_mul(sq.weight[i], vis_fin)
              if wp.length_sq(contrib) > 0.0:
                _add_direct_radiance(sq, dst, contrib, flags)
              st.active[i] = 0
            else:
              st.origin[i] = hit_p + d * eps
              st.remaining[i] = rem
          else:
            # Shadow-linked occluder: check translucent shadow transmittance if enabled (2-slot
            # entry/exit instance deduplication).
            passed = False
            if (
              (flags & wp.static(SH_FLAG_TRANSLUCENT)) != 0
              and gi >= 0
              and gi < wp.static(rt_trace.FLEX_INSTANCE)
              and gi < geo.instance_shadow_transmit.shape[0]
            ):
              tr = geo.instance_shadow_transmit[gi]
              if tr[0] > 0.0 or tr[1] > 0.0 or tr[2] > 0.0:
                seen = st.last_inst[i]
                if gi == seen[0] or gi == seen[1]:
                  vis_next = st.vis[i]
                else:
                  st.last_inst[i] = wp.vec2i(gi, seen[0])
                  tr_eff = tr if (flags & wp.static(SH_FLAG_TINTED)) != 0 else wp.vec3(color.luminance(tr))
                  vis_next = wp.cw_mul(st.vis[i], tr_eff)
                if wp.length_sq(vis_next) > 1.0e-6:
                  d = st.direction[i]
                  hit_p = st.origin[i] + d * t_hit
                  eps = ray_offset(hit_p, offset_floor(geo, gi))
                  rem = st.remaining[i] - (t_hit + eps)
                  st.vis[i] = vis_next
                  if rem <= 0.0 or final_step != 0:
                    if (flags & wp.static(SH_FLAG_SOFT)) != 0:
                      _scatter_soft_shadow_hit(sq, i, sq.weight[i], vis_next, -1.0)
                    contrib = wp.cw_mul(sq.weight[i], vis_next)
                    if wp.length_sq(contrib) > 0.0:
                      _add_direct_radiance(sq, dst, contrib, flags)
                    st.active[i] = 0
                  else:
                    st.origin[i] = hit_p + d * eps
                    st.remaining[i] = rem
                  passed = True
            if not passed:
              if (flags & wp.static(SH_FLAG_SOFT)) != 0:
                _scatter_soft_shadow_hit(sq, i, sq.weight[i], wp.vec3(0.0), t_hit)
              st.active[i] = 0
      i += step

  return linked_shadow_step
