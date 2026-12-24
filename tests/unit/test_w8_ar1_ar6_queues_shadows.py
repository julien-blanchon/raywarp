"""Regression tests for `AR-1` (`C3` compact chunked refl/glass/penumbra/_rich_vis VRAM) &
`AR-6` (OptiX 9.0 `optixTraverse` zero-CH/MS shadows, translucent decoupling/AABB bypass,
zero-soft-light bypass, Top-1 key-light penumbra, and 8x4 warp-uniform temporal compaction).
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import warp as wp

import raywarp as rw
from raywarp.core.shade.materials.octahedral import pack_unit, unpack_unit
from raywarp.core.shade.shadows import penumbra as shadow_penumbra
from raywarp.core.trace.optix import dispatch, rich_post, thin_optix
from raywarp.core.trace.optix.device import thin_fast_rich_programs
from raywarp.core.trace.optix.wavefront import WavefrontRenderer
from raywarp.core.trace.rays import primary
from raywarp.scene import Camera, InstanceKind, Light, Material, SceneBuilder

CPU = wp.get_device("cpu")


def _tx(pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
  m = np.eye(4, dtype=np.float32)[:3]
  m[:, 3] = pos
  return m


def _simple_sun_scene() -> rw.scene.Scene:
  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=_tx(), size=(10.0, 10.0, 0.1), material=m)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.0, 0.5)), size=(0.3, 0.3, 0.3), material=m)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0, angle=0.05))
  b.add_camera("main", Camera(xform=_tx((0.0, -3.0, 1.5)), focal_length=24.0))
  return b.build()


# ---------------------------------------------------------------------------------------------
# 1. Compact FP16 / octahedral / RGB10A2 queue round-trip & byte sizing (`AR-1` C3)
# ---------------------------------------------------------------------------------------------


@wp.kernel
def _test_pack_roundtrip_kernel(
  open_in: wp.array1d[wp.vec3],
  spr_in: wp.array1d[wp.float32],
  dir_in: wp.array1d[wp.vec3],
  coat_in: wp.array1d[wp.vec3],
  worlds_in: wp.array1d[wp.int32],
  cams_in: wp.array1d[wp.int32],
  open_out: wp.array1d[wp.vec3],
  spr_out: wp.array1d[wp.float32],
  dir_out: wp.array1d[wp.vec3],
  coat_out: wp.array1d[wp.vec3],
  worlds_out: wp.array1d[wp.int32],
  cams_out: wp.array1d[wp.int32],
):
  i = wp.tid()
  h = thin_fast_rich_programs.pack_rq_vec4h(open_in[i], spr_in[i])
  open_out[i] = thin_fast_rich_programs.unpack_rq_vec3(h)
  spr_out[i] = float(h[3])
  d_pk = pack_unit(dir_in[i])
  dir_out[i] = unpack_unit(d_pk)
  c_pk = thin_fast_rich_programs.pack_rq_rgb10a2(coat_in[i])
  coat_out[i] = thin_fast_rich_programs.unpack_rq_rgb10a2(c_pk)
  wc_pk = thin_fast_rich_programs.pack_rq_world_cam(worlds_in[i], cams_in[i])
  worlds_out[i] = int(wc_pk & wp.uint32(0x3FFFFF))
  cams_out[i] = int(wc_pk >> wp.uint32(22))


def _lin_to_srgb(x: np.ndarray) -> np.ndarray:
  c = np.clip(x, 0.0, 1.0)
  return np.where(c <= 0.0031308, 12.92 * c, 1.055 * np.power(np.maximum(c, 1e-12), 1.0 / 2.4) - 0.055)


def test_compact_queue_fp16_oct_rgb10a2_roundtrip():
  """`vec4h` HDR + snorm16 octahedral dir + `RGB10A2` coat weight + `world_cam` packing meet
  strict `< 1e-4` sRGB MAE and preserve high-chroma HDR without RGB9E5 channel wipeout."""
  rng = np.random.default_rng(42)
  n = 4096
  open_np = np.power(10.0, rng.uniform(-4.0, 2.0, size=(n, 3))).astype(np.float32)
  # High-chroma HDR stress sample where RGB9E5 wipes out G/B channels:
  open_np[0] = np.array([50.0, 0.05, 0.05], dtype=np.float32)
  spr_np = rng.uniform(0.0, 1.5, size=(n,)).astype(np.float32)
  raw_d = rng.normal(size=(n, 3)).astype(np.float32)
  dir_np = raw_d / np.maximum(np.linalg.norm(raw_d, axis=1, keepdims=True), 1e-6)
  coat_np = rng.uniform(0.0, 1.0, size=(n, 3)).astype(np.float32)
  worlds_np = rng.integers(0, 65536, size=(n,), dtype=np.int32)
  cams_np = rng.integers(0, 16, size=(n,), dtype=np.int32)

  open_out = wp.zeros(n, dtype=wp.vec3, device=CPU)
  spr_out = wp.zeros(n, dtype=wp.float32, device=CPU)
  dir_out = wp.zeros(n, dtype=wp.vec3, device=CPU)
  coat_out = wp.zeros(n, dtype=wp.vec3, device=CPU)
  worlds_out = wp.zeros(n, dtype=wp.int32, device=CPU)
  cams_out = wp.zeros(n, dtype=wp.int32, device=CPU)

  wp.launch(
    _test_pack_roundtrip_kernel,
    dim=n,
    inputs=[
      wp.array(open_np, dtype=wp.vec3, device=CPU),
      wp.array(spr_np, dtype=wp.float32, device=CPU),
      wp.array(dir_np, dtype=wp.vec3, device=CPU),
      wp.array(coat_np, dtype=wp.vec3, device=CPU),
      wp.array(worlds_np, dtype=wp.int32, device=CPU),
      wp.array(cams_np, dtype=wp.int32, device=CPU),
    ],
    outputs=[open_out, spr_out, dir_out, coat_out, worlds_out, cams_out],
    device=CPU,
  )

  o_rt = open_out.numpy()
  srgb_mae = float(np.mean(np.abs(_lin_to_srgb(o_rt) - _lin_to_srgb(open_np))))
  assert srgb_mae < 1e-4, f"FP16 vec4h sRGB MAE too high: {srgb_mae}"
  np.testing.assert_allclose(o_rt[0], open_np[0], rtol=1e-3, atol=1e-4)

  d_rt = dir_out.numpy()
  ang_err = np.arccos(np.clip(np.sum(d_rt * dir_np, axis=1), -1.0, 1.0))
  assert float(np.mean(ang_err)) < 1e-4
  assert float(np.max(ang_err)) < 2e-3

  c_rt = coat_out.numpy()
  assert float(np.max(np.abs(c_rt - coat_np))) <= (0.5 / 1023.0) + 1e-6

  np.testing.assert_array_equal(worlds_out.numpy(), worlds_np)
  np.testing.assert_array_equal(cams_out.numpy(), cams_np)


def test_queues_hold_only_what_the_frame_needs():
  """`OptixThinTracer._ensure_refl_queue` allocates 52 bytes a reflection ray (68 with coats, 4 more
  for the indirect output) and, only with shadows, a point and its rays for every pixel."""
  assert thin_optix.OPTIX_REFL_CHUNK_THREADS == 4_194_304

  tracer = thin_optix.OptixThinTracer(SimpleNamespace(), CPU)  # type: ignore[arg-type]
  cap = 1024
  rq = tracer._ensure_refl_queue(
    needed_rays=cap,
    needed_res=cap,
    coated=False,
    layers=0,
    split=False,
    sums=True,
    shadow_rays=0,
    shadow_surface=False,
    shadow_rest=False,
    shadow_head=False,
  )
  # pix_id(8) + origin_cone(16) + ray_dir(4) + open_spr(8) + wt_cspr(8) + normals_head(8)
  rays = (rq.pix_id, rq.origin_cone, rq.ray_dir, rq.open_spr, rq.wt_cspr, rq.normals_head)
  assert sum(a.capacity for a in rays) == cap * 52
  assert rq.sum_pixel.capacity == cap * 8
  assert rq.pixel_sum.capacity == cap * 16
  assert rq.unscale.shape == rq.shadow_origin.shape == rq.shadow_ray.shape == (1,)

  rq = tracer._ensure_refl_queue(
    needed_rays=cap,
    needed_res=cap,
    coated=True,
    layers=0,
    split=True,
    sums=True,
    shadow_rays=9,
    shadow_surface=True,
    shadow_rest=True,
    shadow_head=True,
  )
  assert rq.unscale.capacity == cap * 4
  assert rq.coat_dir.capacity + rq.coat_open.capacity + rq.coat_weight.capacity == cap * 16
  assert rq.shadow_surface is not None and rq.shadow_rest is not None and rq.shadow_head is not None
  point = (
    rq.shadow_mark,
    rq.shadow_origin,
    rq.shadow_lit,
    rq.shadow_share,
    rq.shadow_pixel,
    rq.shadow_surface,
    rq.shadow_rest,
    rq.shadow_head,
    rq.shadow_ray,
  )
  assert sum(a.capacity for a in point) == cap * thin_optix._shadow_point_bytes(9, surface=True, rest=True, head=True)
  assert rq.shadow_ray.capacity == cap * 9 * 8


def test_franka_in_512_worlds_fits_in_memory():
  """Memory of Franka at 512x512 in 512 worlds, with its own two lamps and with many: 8 shaded one
  by one and the next in rank. A part is the whole worlds whose points fit in `SHADOW_BYTES`, one
  reflection ray per pixel, `_rich_vis_t` = 0 B via out.depth."""
  world = 512 * 512
  mib = 1024 * 1024
  other_mib = 12_220.0 - 6_144.0 - 1_536.0  # outputs, TAA, scene, BVH
  for rays, rest, most_gib in ((2, False, 5.2), (9, True, 5.31)):
    point = thin_optix._shadow_point_bytes(rays, surface=False, rest=rest, head=False)
    chunk_pix = min(thin_optix.OPTIX_REFL_CHUNK_THREADS, thin_optix.SHADOW_BYTES // point) // world * world
    queues_mib = chunk_pix * (52 + 8 + 16 + 4) / mib  # rays + sums' pixels + sums + vis_inst
    penumbra_mib = chunk_pix * 12 / mib
    shadows_mib = chunk_pix * point / mib
    total_gib = (other_mib + queues_mib + penumbra_mib + shadows_mib) / 1024.0
    assert chunk_pix == 16 * world
    assert shadows_mib <= 640.0
    assert total_gib <= most_gib, f"{rays} rays: {total_gib:.3f} GiB, more than {most_gib}"


def test_resolve_writes_the_pixels_that_took_their_slot():
  """`make_resolve_pixels` writes exact HDR where a slot names a pixel, and nothing elsewhere."""
  sc = _simple_sun_scene()
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings().replace(rw.FAST).replace(outputs=rw.Outputs.of("rgb", "hdr"))
    r = rw.Renderer(gpu, nworld=2, resolution=(16, 12), settings=cfg)
    try:
      r.render(None)
      ctx = r.context()
      fr = r.debug.frame(None)
      wf = getattr(r._backend, "_wavefront", None)  # noqa: SLF001
      assert isinstance(wf, WavefrontRenderer)
      _geo, _mats, _lights, cams, env, out = wf._get_structs(ctx, fr)  # noqa: SLF001
      res_cap = 8
      res_pix = wp.array(
        np.array(
          [
            [(0 << 22) | 0, 5],
            [(0 << 22) | 1, 17],
            *([(0xFFFFFFFF, 0)] * (res_cap - 2)),
          ],
          dtype=np.uint32,
        ),
        dtype=wp.vec2ui,
        device=CPU,
      )
      gacc_np = np.full((res_cap, 4), 9.0, dtype=np.float32)
      gacc_np[0] = [1.25, 2.5, 3.75, 1.0]
      gacc_np[1] = [0.5, 0.25, 4.0, 0.8]
      gacc = wp.array(gacc_np, dtype=wp.vec4, device=CPU)
      before = ctx.buffers.flat["hdr"].numpy()

      wp.launch(
        rich_post.make_resolve_pixels(),
        dim=res_cap,
        inputs=[cams, env, res_pix, gacc, wp.empty(0, dtype=wp.vec4, device=CPU), 0, 1],
        outputs=[out],
        device=CPU,
      )
      hdr = ctx.buffers.flat["hdr"].numpy()
      np.testing.assert_allclose(hdr[0, 5], [1.25, 2.5, 3.75], atol=1e-5)
      np.testing.assert_allclose(hdr[1, 17], [0.5, 0.25, 4.0], atol=1e-5)
      before[0, 5], before[1, 17] = hdr[0, 5], hdr[1, 17]
      np.testing.assert_array_equal(hdr, before)  # the slots of no pixel write nothing
    finally:
      r.close()


@wp.kernel
def _fill_test_soft(
  w_in: int,
  meta_out: wp.array2d[wp.uint32],
  unsh_out: wp.array2d[wp.uint32],
  hdr_out: wp.array2d[wp.vec3],
):
  ww, idx = wp.tid()
  x = idx % w_in
  st = 1 if x < (w_in // 2 + ww) else 2
  gm = shadow_penumbra.pack_geom_meta(wp.vec3(0.0, 0.0, 1.0), 3.0)
  meta_out[ww, idx] = shadow_penumbra.pack_soft_meta(gm, 1.5, st)
  u_col = wp.vec3(1.0 + 0.25 * float(ww), 0.8, 0.6)
  unsh_out[ww, idx] = shadow_penumbra.pack_rgb9e5(u_col)
  hdr_out[ww, idx] = u_col if st == 1 else wp.vec3(0.0)


def test_chunked_penumbra_matches_unchunked_bit_exact():
  """Whole-world chunked `launch_filter_soft_shadows(unit_offset=u0, nunit=u_cnt)` is bit-exact
  against full-frame unchunked execution across multiple worlds."""
  sc = _simple_sun_scene()
  w, h, nworld = 32, 16, 4
  nray = w * h
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings().replace(rw.FAST).replace(outputs=rw.Outputs.of("rgb", "hdr"))
    r = rw.Renderer(gpu, nworld=nworld, resolution=(w, h), settings=cfg)
    try:
      ctx = r.context()
      fr = r.debug.frame(None)
      cams = ctx.camera_struct(fr)
      out = ctx.buffers.struct(ctx.output_tables())
      hdr_buf = ctx.buffers.flat["hdr"]

      meta_2d = wp.zeros((nworld, nray), dtype=wp.uint32, device=CPU)
      unsh_2d = wp.zeros((nworld, nray), dtype=wp.uint32, device=CPU)
      hdr_2d = wp.zeros((nworld, nray), dtype=wp.vec3, device=CPU)
      wp.launch(_fill_test_soft, dim=(nworld, nray), inputs=[w], outputs=[meta_2d, unsh_2d, hdr_2d], device=CPU)
      meta_all = meta_2d.numpy()
      unsh_all = unsh_2d.numpy()
      soft_all = np.zeros((nworld, nray), dtype=np.uint32)
      hdr_init = hdr_2d.numpy()

      # Reference: unchunked full frame (unit_offset=-1).
      wp.copy(hdr_buf, wp.array(hdr_init, dtype=wp.vec3, device=CPU))
      rich_post.launch_filter_soft_shadows(
        ctx,
        cams,
        out,
        wp.array(soft_all.reshape(-1), dtype=wp.uint32, device=CPU),
        wp.array(unsh_all.reshape(-1), dtype=wp.uint32, device=CPU),
        wp.array(meta_all.reshape(-1), dtype=wp.uint32, device=CPU),
        1,
        CPU,
        unit_offset=-1,
      )
      ref = hdr_buf.numpy().copy()

      # Chunked: 2 worlds per chunk (buffers sized to 2 * nray instead of 4 * nray!).
      wp.copy(hdr_buf, wp.array(hdr_init, dtype=wp.vec3, device=CPU))
      for u0 in range(0, nworld, 2):
        rich_post.launch_filter_soft_shadows(
          ctx,
          cams,
          out,
          wp.array(soft_all[u0 : u0 + 2].reshape(-1), dtype=wp.uint32, device=CPU),
          wp.array(unsh_all[u0 : u0 + 2].reshape(-1), dtype=wp.uint32, device=CPU),
          wp.array(meta_all[u0 : u0 + 2].reshape(-1), dtype=wp.uint32, device=CPU),
          1,
          CPU,
          unit_offset=u0,
          nunit=2,
        )
      got = hdr_buf.numpy().copy()
      assert float(np.max(np.abs(got - ref))) == 0.0
      assert float(np.max(np.abs(got - hdr_init))) > 1e-3
    finally:
      r.close()


def test_write_rich_motion_recovers_depth_without_vis_t():
  """`make_write_rich_motion` with `vis_t` omitted (`0 B` `_rich_vis_t`) + chunked `vis_inst`
  matches the renderer's exact primary-hit motion vectors to FP32 precision."""
  sc = _simple_sun_scene()
  w, h, nworld = 16, 12, 2
  nray = w * h
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings().replace(rw.BALANCED).replace(outputs=rw.Outputs.of("rgb", "depth", "motion"))
    r = rw.Renderer(gpu, nworld=nworld, resolution=(w, h), settings=cfg, cameras=[rw.CameraSpec(fovy=50.0)])
    try:
      # The kernel serves the image's shifted rays, before the pixel-centre ray writes over their
      # depth and motion: without that ray, the buffers keep the kernel's input and result.
      r._centres = None  # noqa: SLF001
      p1 = np.tile(np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32), (nworld, 1, 1))
      r.camera_pose.assign(p1)
      r.render(None)
      ctx = r.context()
      assert ctx.history is not None and ctx.history.motion is not None
      prev_cam_f1 = ctx.history.struct.prev_camera.numpy().copy()
      # Shift camera pose on frame 2 so motion vectors are non-trivial.
      p2 = np.tile(np.array([[[0.35, 0.15, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32), (nworld, 1, 1))
      r.camera_pose.assign(p2)
      r.render(None)
      fr2 = r.debug.frame(None)
      wf2 = getattr(r._backend, "_wavefront", None)  # noqa: SLF001
      assert isinstance(wf2, WavefrontRenderer)
      geo, _mats, _lights, cams, _env, out = wf2._get_structs(ctx, fr2)  # noqa: SLF001
      mot_ref = ctx.history.motion.numpy().copy()
      depth_np = ctx.buffers.flat["depth"].numpy()
      # Restore frame-1 prev_camera so re-running write_rich_motion reproduces frame 2's motion.
      ctx.history.struct.prev_camera.assign(prev_cam_f1)
      tmp = ctx.history.struct
      vis_inst_np = np.where((depth_np > 0.0) & np.isfinite(depth_np), 0, -1).astype(np.int32)

      # Chunked (1 world/chunk) with empty vis_t (recovers exact hit_dist from planar out.depth).
      ctx.history.motion.zero_()
      empty_vec3 = wp.empty(0, dtype=wp.vec3, device=CPU)
      empty_mat33 = wp.empty(0, dtype=wp.mat33, device=CPU)
      empty_t = wp.empty(0, dtype=wp.float32, device=CPU)
      for u0 in range(nworld):
        wp.launch(
          rich_post.make_write_rich_motion(primary.PINHOLE),
          dim=(1, nray),
          inputs=[
            geo,
            cams,
            wp.array(vis_inst_np[u0].reshape(-1), dtype=wp.int32, device=CPU),
            empty_t,
            empty_vec3,
            empty_mat33,
            0,
            1,
            nray,
            w,
            h,
            u0,
          ],
          outputs=[out, tmp],
          device=CPU,
        )
      mot_got = ctx.history.motion.numpy().copy()
      assert float(np.max(np.abs(mot_ref))) > 1e-2
      np.testing.assert_allclose(mot_got, mot_ref, atol=1e-4, rtol=1e-4)
    finally:
      r.close()


# ---------------------------------------------------------------------------------------------
# 3. Zero-soft-light bypass (`Newton G1`) & translucent marker decoupling (`Franka`)
# ---------------------------------------------------------------------------------------------


def test_sun_only_balanced_bypasses_penumbra_and_quality_enables_it():
  """A sun-only scene in `BALANCED` (`sun_disc=False`) has `has_soft_casters=False` and bypasses
  penumbra buffer allocation (`0 B`), while `QUALITY` (`samples=2`) enables penumbra."""
  sc = _simple_sun_scene()
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    r_bal = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=rw.RenderSettings().replace(rw.BALANCED))
    try:
      ctx = r_bal.context()
      assert not ctx.effective.sun_disc
      caps = dispatch._derive_scene_caps(ctx, dispatch._cached_static_scene_caps(ctx))
      assert caps.has_soft_casters is False
      r_bal.render(None)
      wf_bal = getattr(r_bal._backend, "_wavefront", None)  # noqa: SLF001
      assert isinstance(wf_bal, WavefrontRenderer)
      assert wf_bal.pixels._soft_meta is None  # noqa: SLF001
    finally:
      r_bal.close()

    r_qual = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=rw.RenderSettings().replace(rw.QUALITY))
    try:
      ctx_q = r_qual.context()
      assert ctx_q.effective.sun_disc
      caps_q = dispatch._derive_scene_caps(ctx_q, dispatch._cached_static_scene_caps(ctx_q))
      assert caps_q.has_soft_casters is True
    finally:
      r_qual.close()
