"""Wave-5 Lane 4 (`W5-4`) unit tests: kernel cache, compile-time slashing, warmup, prune,
bake_cache, resolve zero-sync, pinned D2H, and Audit-2 OptiX P0/P1 fixes."""

from __future__ import annotations

import hashlib
import math
import os
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from fixtures.optix_codegen import cuda_source

import raywarp as rw
from raywarp.cache import prune, store
from raywarp.core.build.variants import resolve
from raywarp.core.pipeline import warmup as pipeline_warmup
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.platform import device as device_lib
from raywarp.core.trace.optix import dispatch
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs
from raywarp.scene import Camera, InstanceKind, Light, Material, SceneBuilder


def _tx(pos: tuple[float, float, float]) -> np.ndarray:
  m = np.zeros((3, 4), dtype=np.float32)
  m[0, 0] = m[1, 1] = m[2, 2] = 1.0
  m[:, 3] = pos
  return m


def _look_xform(eye: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  e = np.asarray(eye, dtype=np.float64)
  t = np.asarray(target, dtype=np.float64)
  fwd = t - e
  fwd = fwd / math.sqrt(float(np.sum(fwd * fwd)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  right = right / math.sqrt(float(np.sum(right * right)))
  up = np.cross(right, fwd)
  m = np.zeros((3, 4), dtype=np.float32)
  m[:, 0], m[:, 1], m[:, 2], m[:, 3] = right, up, -fwd, e
  return m


def _scene_with_lights(nlight: int) -> rw.Scene:
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.7))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_floor)
  for k in range(nlight):
    b.add_light(Light.point((float(k) * 0.5 - 1.0, -1.0, 2.5), intensity=20.0))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.5), (0.0, 0.0, 0.5)), focal_length=24.0))
  return b.build()


# ---------------------------------------------------------------------------
# 3. store.py: stale local files.json re-downloads automatically
# ---------------------------------------------------------------------------


def test_store_listing_redownloads_stale_files_json(tmp_path: Path) -> None:
  remote = tmp_path / "remote"
  local = tmp_path / "local"
  remote.mkdir()
  local.mkdir()
  (remote / "a.bin").write_bytes(b"hello")
  valid_bytes = store.Listing.of(remote)
  expected_sha = hashlib.sha256(valid_bytes).hexdigest()
  (remote / store.FILES).write_bytes(valid_bytes)

  # Pre-populate a stale local files.json with mismatched sha256.
  (local / store.FILES).write_bytes(b'{"files": {"stale": ["00", 1]}}')
  lst = store.listing(local, remote.as_uri(), expected_sha)
  assert "a.bin" in lst.files
  assert hashlib.sha256((local / store.FILES).read_bytes()).hexdigest() == expected_sha


# ---------------------------------------------------------------------------
# 5. cache/prune
# ---------------------------------------------------------------------------


def test_prune_deletes_mdl_conversions(tmp_path: Path) -> None:
  mdl = tmp_path / "mdl" / "a.npy"
  mdl.parent.mkdir(parents=True)
  mdl.write_bytes(b"1" * 100)
  os.utime(mdl, (1000.0, 1000.0))

  done = prune.prune(0, tmp_path)
  assert done.removed == 1
  assert not mdl.exists()


# ---------------------------------------------------------------------------
# 6. bake_cache: narrow CODE_PACKAGES + uint64 data vs handle hashing
# ---------------------------------------------------------------------------


def test_bake_cache_narrow_packages_and_uint64_data_hashing() -> None:
  assert "raywarp.core" not in bake_cache.CODE_PACKAGES
  assert "raywarp.core.shade" in bake_cache.CODE_PACKAGES
  assert "raywarp.core.trace" in bake_cache.CODE_PACKAGES

  @wp.struct
  class _LinkAndHandleStruct:
    light_link: wp.array1d[wp.uint64]
    mesh_bvh_id: wp.array1d[wp.uint64]

  s1 = _LinkAndHandleStruct()
  s1.light_link = wp.array([0x1], dtype=wp.uint64, device="cpu")
  s1.mesh_bvh_id = wp.array([111], dtype=wp.uint64, device="cpu")

  s2 = _LinkAndHandleStruct()
  s2.light_link = wp.array([0x1], dtype=wp.uint64, device="cpu")
  s2.mesh_bvh_id = wp.array([999], dtype=wp.uint64, device="cpu")  # handle change must NOT change digest

  s3 = _LinkAndHandleStruct()
  s3.light_link = wp.array([0x3], dtype=wp.uint64, device="cpu")  # data mask change MUST change digest
  s3.mesh_bvh_id = wp.array([111], dtype=wp.uint64, device="cpu")

  d1 = bake_cache.Digest("t", None).struct(s1).hexdigest()
  d2 = bake_cache.Digest("t", None).struct(s2).hexdigest()
  d3 = bake_cache.Digest("t", None).struct(s3).hexdigest()
  assert d1 == d2
  assert d1 != d3


# ---------------------------------------------------------------------------
# 7. resolve.py zero redundant host_copy + warmup completeness
# ---------------------------------------------------------------------------


def test_resolve_avoids_redundant_host_copy(monkeypatch: pytest.MonkeyPatch) -> None:
  sc = _scene_with_lights(2)
  gpu = rw.upload(sc, device="cpu")
  calls = [0]
  orig = resolve.host_copy

  def counted(a: wp.array) -> np.ndarray:
    calls[0] += 1
    return orig(a)

  monkeypatch.setattr(resolve, "host_copy", counted)
  r = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    per_world=rw.PerWorld(material=["tex_variation"]),
    settings=rw.RenderSettings().replace(rw.FAST).replace(gi=rw.settings.GI(enabled=False)),
  )
  try:
    first_calls = calls[0]
    r.update_settings(**{"post.tone_mapper": "aces"})
    r.update_settings(**{"post.tone_mapper": "pbr_neutral"})
    assert calls[0] == first_calls, "repeated resolve_features must not re-run host_copy"
  finally:
    r.close()


def test_pipeline_warmup_includes_decals() -> None:
  sc = _scene_with_lights(1)
  gpu = rw.upload(sc, device="cpu")

  # Decals (when hdr + position + normal are enabled)
  r_dec = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    settings=rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      gi=rw.settings.GI(enabled=False),
      outputs=rw.Outputs.of("rgb", "hdr", "position", "normal"),
    ),
  )
  try:
    names = {k.key for k in pipeline_warmup._post_kernels(r_dec.context())}  # noqa: SLF001
    assert any("decal" in n for n in names)
  finally:
    r_dec.close()


# ---------------------------------------------------------------------------
# 8. Pinned D2H helper + Audit-2 OptiX P0-4, P0-5, P1-8
# ---------------------------------------------------------------------------


def test_pinned_host_copy_cpu_exactness() -> None:
  arr_f = wp.array(np.arange(24).astype(np.float32).reshape(4, 6), device="cpu")
  np.testing.assert_array_equal(device_lib.pinned_host_copy(arr_f), arr_f.numpy())
  arr_v = wp.array(np.arange(12).astype(np.float32).reshape(4, 3), dtype=wp.vec3, device="cpu")
  np.testing.assert_array_equal(device_lib.pinned_host_copy(arr_v), arr_v.numpy())


def test_p0_5_shadows_max_casters_enforced_in_dispatch() -> None:
  sc6 = _scene_with_lights(6)
  gpu = rw.upload(sc6, device="cpu")
  # AR-3 Gate 1: budget <= 4 (`max_casters=2`) runs inline on OptiX (`fast`/`rich`), while
  # software inline still rejects `budget > 0`, and `budget > 4` (`max_casters=5`) routes to WF.
  r_bud = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    settings=rw.RenderSettings()
    .replace(rw.FAST)
    .replace(gi=rw.settings.GI(enabled=False))
    .replace({"shadows.max_casters": 2, "lighting.max_exact": None}),
  )
  try:
    ctx = r_bud.context()
    assert ctx.effective.shadows and ctx.effective.budget == 2
    assert dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits) == "fast"
  finally:
    r_bud.close()

  # budget > 4 (`max_casters=5` on 6 casters) -> must route to Wavefront!
  r_over = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    settings=rw.RenderSettings()
    .replace(rw.FAST)
    .replace(gi=rw.settings.GI(enabled=False))
    .replace({"shadows.max_casters": 5, "lighting.max_exact": None}),
  )
  try:
    ctx = r_over.context()
    assert ctx.effective.shadows and ctx.effective.budget == 5
    assert dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits) == "none"
  finally:
    r_over.close()

  # With max_casters=None -> eff.budget == 0 -> eligible for inline fast!
  r_unb = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    settings=rw.RenderSettings()
    .replace(rw.FAST)
    .replace(gi=rw.settings.GI(enabled=False))
    .replace({"shadows.max_casters": None, "lighting.max_exact": None}),
  )
  try:
    ctx = r_unb.context()
    assert ctx.effective.budget == 0
    assert dispatch.inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits) == "fast"
  finally:
    r_unb.close()


def test_launch_parameters_stay_under_their_ceiling() -> None:
  assert thin_fast_rich_programs.rich_params_size() <= 7680
  assert thin_fast_programs.fast_params_size() <= 7680
  # K003 lost ABBA 0/4 and must remain cleanly deleted (one code path).
  assert not hasattr(thin_fast_rich_programs, "make_filter_soft_shadows_and_motion")


def test_k007_bloom_bottom_turnaround_registered_and_cpu_safe() -> None:
  from raywarp.core.post.display import bloom as bloom_lib

  assert bloom_lib._bottom_turnaround in bloom_lib.PYRAMID_KERNELS  # noqa: SLF001
  rng = np.random.default_rng(11)
  hdr = wp.array(rng.uniform(0.0, 6.0, size=(2, 64, 64, 3)).astype(np.float32), dtype=wp.vec3, device="cpu")
  before = hdr.numpy().copy()
  bl = bloom_lib.Bloom("cpu", nworld=2, width=64, height=64)
  bl.apply(hdr, strength=0.2, threshold=1.0, knee=0.5)
  after = hdr.numpy()
  assert np.isfinite(after).all()
  assert float(np.mean(after - before)) > 0.01


def test_fast_programs_generate_cuda_code() -> None:
  """`make_sample_maps` reads no `Materials` field that `FastCoatMaterials` lacks."""
  for program in thin_fast_programs.FAST_RAYGENS:
    assert program in cuda_source(thin_fast_programs.build_fast(program))
