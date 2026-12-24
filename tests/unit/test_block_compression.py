"""Block compressed textures: which images, exact storage, the disk cache, bounded memory."""

from __future__ import annotations

import math
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest
import warp as wp
from fixtures import bc_decode

import raywarp as rw
from raywarp._base.types import TEX_LAYOUT_BC5_NORMAL
from raywarp.core.pipeline.platform.device import DeviceCaps, host_copy
from raywarp.core.pipeline.textures import cache as tex_cache
from raywarp.core.pipeline.textures import compressed as bc
from raywarp.core.pipeline.textures import uploader as tex_uploader
from raywarp.core.pipeline.textures.compressed import _prepare_u8_device_flat, encode_level_gpu
from raywarp.core.pipeline.textures.formats import DEFAULT_STORAGE, EXACT_STORAGE, TextureStorage
from raywarp.core.shade.materials import texture as mat_tex


@wp.kernel
def _apply_bc5_layout_kernel(
  sample_xy: wp.array1d[wp.vec4],
  out: wp.array1d[wp.vec4],
):
  i = wp.tid()
  out[i] = mat_tex.apply_layout(sample_xy[i], wp.static(TEX_LAYOUT_BC5_NORMAL))


def _block_bytes(blocks: bc.BcDeviceBlocks) -> bc.BcBytes:
  return blocks.numpy().view(np.uint8).reshape(-1)


def _psnr(ref: np.ndarray, test: np.ndarray) -> float:
  mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
  return 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


CPU = wp.get_device("cpu")


FAKE_CUDA_CAPS = DeviceCaps(
  alias="cuda:0",
  kind="cuda",
  arch=89,
  rt_cores=True,
  graphs=True,
  pinned=True,
  device_textures=True,
  parallel_launch=True,
)


def _mock_cuda_uploader(monkeypatch: pytest.MonkeyPatch) -> None:
  """Routes `uploader.host_texture` through CUDA storage selection while executing Warp BC
  encoders on CPU so every codec decision is exercised end-to-end on CPU-only machines."""
  monkeypatch.setattr(tex_uploader, "device_caps", lambda _dev: FAKE_CUDA_CAPS)
  orig_encode = bc.encode_chain_gpu
  monkeypatch.setattr(
    bc,
    "encode_chain_gpu",
    lambda levels, fmt, *, device=None: orig_encode(levels, fmt, device="cpu"),
  )


def test_bc5_device_normal_reconstruction() -> None:
  """`texture.apply_layout` with `TEX_LAYOUT_BC5_NORMAL` reconstructs unit Z from stored XY."""
  nx = np.array([0.0, 0.5, -0.4, 0.6], dtype=np.float32)
  ny = np.array([0.0, -0.5, 0.3, 0.6], dtype=np.float32)
  nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
  inp = np.column_stack([nx * 0.5 + 0.5, ny * 0.5 + 0.5, np.zeros(4), np.ones(4)]).astype(np.float32)
  d_in = wp.array(inp, dtype=wp.vec4, device="cpu")
  d_out = wp.empty(4, dtype=wp.vec4, device="cpu")
  wp.launch(_apply_bc5_layout_kernel, dim=4, inputs=[d_in], outputs=[d_out], device="cpu")
  got = host_copy(d_out)
  expected_z = nz * 0.5 + 0.5
  np.testing.assert_allclose(got[:, 0], inp[:, 0], atol=1e-5)
  np.testing.assert_allclose(got[:, 1], inp[:, 1], atol=1e-5)
  np.testing.assert_allclose(got[:, 2], expected_z, atol=1e-5)


def test_bc_cache_v4_roundtrip_and_settings(tmp_path: Path) -> None:
  """Disk cache persists BC mip chains; TextureStorage.compression disables on CPU."""
  ts = TextureStorage(compression="auto")
  assert ts.compression == "auto"
  # CPU transparently uncompressed (srgb8=False).
  assert ts.on(srgb8=False).compression == "none"
  assert ts.on(srgb8=True).compression == "auto"
  with pytest.raises(ValueError, match="compression"):
    TextureStorage(compression="invalid")  # type: ignore[arg-type]

  # Disk cache v4 round-trip for BC5 16x16 mip chain (3 levels >= 4x4: 16, 8, 4).
  assert tex_cache.bc_level_shapes(16, 16) == [(16, 16, 1), (8, 8, 1), (4, 4, 1)]
  assert tex_cache.bc_level_shapes(24, 24) == [(24, 24, 1), (12, 12, 1)]
  assert tex_cache.bc_level_shapes(64, 16) == [(64, 16, 1), (32, 8, 1), (16, 4, 1)]
  rng = np.random.default_rng(3)
  levels_rgba = [rng.integers(0, 256, size=(s, s, 4), dtype=np.uint8) for s in (16, 8, 4)]
  bc_levels = [_block_bytes(b) for b in bc.encode_chain_gpu(levels_rgba, "bc5", device="cpu")]
  texels = tex_cache.TexelFile(
    digest="0123456789abcdef",
    shape=(16, 16, 2),
    dtype="uint8",
    srgb8=False,
    address=(0, 0),
    compression="bc5",
  )
  tex_cache.save_levels(tmp_path, bc_levels, texels)
  entry_path = tmp_path / "entry.json"
  tex_cache.write_entry(entry_path, TEX_LAYOUT_BC5_NORMAL, texels, {"alpha_mean": 1.0})
  entry = tex_cache.read_entry(entry_path)
  assert entry is not None
  assert entry.layout == TEX_LAYOUT_BC5_NORMAL
  assert entry.texels == texels
  assert tex_cache.level_bytes(texels) == sum(lv.nbytes for lv in bc_levels)
  loaded = tex_cache.load_levels(tmp_path, entry.texels)
  assert loaded is not None
  assert len(loaded) == len(bc_levels)
  for a, b in zip(bc_levels, loaded, strict=True):
    np.testing.assert_array_equal(a, b)


def test_bc_alignment_guard_and_chunked_bc7(monkeypatch: pytest.MonkeyPatch) -> None:
  """Sides that are no multiple of 4 skip block compression, mips stop at 4x4, and an image of more
  than 4096 blocks is encoded in chunks."""
  _mock_cuda_uploader(monkeypatch)
  dev = wp.get_device("cpu")
  storage = TextureStorage(compression="auto")

  # Non-4-aligned and < 4x4 textures must cleanly upload uncompressed (`compression == "none"`).
  for h, w in ((2, 2), (3, 4), (4, 3), (6, 6), (10, 16), (16, 14)):
    img = np.full((h, w, 4), 180, dtype=np.uint8)
    img[..., 3] = 255
    img[0, 0, 0] = 40
    ht = tex_uploader.host_texture(img, srgb=True, storage=storage, device=dev)
    assert ht.texels.compression == "none", f"{w}x{h} should skip BC compression"

  # 4-aligned >= 4x4 texture compresses under explicit BC7 (16, 8, 4 -> 3 levels).
  rng = np.random.default_rng(13)
  img16 = rng.integers(0, 256, size=(16, 16, 4), dtype=np.uint8)
  img16[..., 3] = 255
  ht16 = tex_uploader.host_texture(img16, srgb=True, storage=TextureStorage(compression="bc7"), device=dev)
  assert ht16.texels.compression == "bc7"
  assert len(ht16.levels) == 3

  # Chunked BC7 across > 4096 blocks (256x288 = 4608 blocks -> 2 chunks).
  ch, cw = 256, 288
  yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
  xx /= cw - 1
  yy /= ch - 1
  big = np.clip(np.round(np.stack([xx, yy, 0.5 * (xx + yy), 0.25 + 0.75 * xx], axis=-1) * 255.0), 0, 255).astype(np.uint8)
  bc7_big = _block_bytes(bc.encode_level_gpu(big, "bc7", device="cpu"))
  assert bc7_big.size == (ch // 4) * (cw // 4) * 16
  assert _psnr(big, bc_decode.decode_bc7(bc7_big, ch, cw)) > 36.0


def test_storage_defaults_and_exact_storage_contract(monkeypatch: pytest.MonkeyPatch) -> None:
  """`DEFAULT_STORAGE` uses quality-first `"auto"` compression; `EXACT_STORAGE` stays strictly
  uncompressed on both CPU and CUDA."""
  assert TextureStorage().compression == "auto"
  assert DEFAULT_STORAGE.compression == "auto"
  assert EXACT_STORAGE.color == "float16"
  assert EXACT_STORAGE.compression == "none"
  assert EXACT_STORAGE.on(srgb8=True).compression == "none"
  assert EXACT_STORAGE.on(srgb8=False).compression == "none"

  _mock_cuda_uploader(monkeypatch)
  rng = np.random.default_rng(1)
  img = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  img[..., 3] = 255
  ht_exact = tex_uploader.host_texture(img, srgb=True, storage=EXACT_STORAGE, device=CPU)
  assert ht_exact.texels.compression == "none"
  assert ht_exact.texels.dtype == "float16"

  ht_exact_data = tex_uploader.host_texture(img, srgb=False, normal=True, storage=EXACT_STORAGE, device=CPU)
  assert ht_exact_data.texels.compression == "none"


def test_auto_host_texture_selection_and_size_threshold(monkeypatch: pytest.MonkeyPatch) -> None:
  """End-to-end `uploader.host_texture` under `"auto"` compresses `>= 128x128` PoT opaque sRGB
  (BC7), unit normals (BC5), 2-ch RM (BC5), and 1-ch opacity/roughness (BC4), while leaving `<
  128x128`, non-PoT, 1-ch greyscale sRGB, 3-ch uncorrelated ORM, packed RGBA cutouts, HDR
  float16, and `BORDER` textures uncompressed."""
  _mock_cuda_uploader(monkeypatch)
  rng = np.random.default_rng(42)
  auto = TextureStorage(compression="auto")

  # 1. >= 128x128 PoT opaque sRGB albedo -> BC7.
  albedo = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  albedo[..., 3] = 255
  ht_albedo = tex_uploader.host_texture(albedo, srgb=True, storage=auto, device=CPU)
  assert ht_albedo.texels.compression == "bc7"
  assert ht_albedo.texels.srgb8 is True

  # 2. >= 128x128 PoT normal map: unit normals -> BC5 + TEX_LAYOUT_BC5_NORMAL; with its length
  # (`test_normal_spread.py`: which is stored when) -> uncompressed.
  normal_img = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  normal_img[..., 3] = 255
  ht_length = tex_uploader.host_texture(normal_img, srgb=False, normal=True, storage=auto, device=CPU)
  assert ht_length.texels.compression == "none"
  wrap = (wp.TextureAddressMode.WRAP, wp.TextureAddressMode.WRAP)
  ht_norm = tex_uploader.unit_normal_texture(tex_uploader.normal_map(normal_img, auto), address=wrap, device=CPU)
  assert ht_norm.texels.compression == "bc5"
  assert (ht_norm.layout & TEX_LAYOUT_BC5_NORMAL) != 0

  # 3. >= 128x128 PoT 1-ch opacity / roughness -> BC4.
  opacity = np.full((128, 128, 4), 255, dtype=np.uint8)
  opacity[..., 0] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  ht_op = tex_uploader.host_texture(opacity, srgb=False, storage=auto, device=CPU)
  assert ht_op.texels.compression == "bc4"

  # 4. >= 128x128 PoT 2-ch RM (AO=1, R & M vary) -> BC5.
  rm = np.full((128, 128, 4), 255, dtype=np.uint8)
  rm[..., 1] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  rm[..., 2] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  ht_rm = tex_uploader.host_texture(rm, srgb=False, storage=auto, device=CPU)
  assert ht_rm.texels.compression == "bc5"

  # 5. < 128x128 (64x64, 128x64) -> uncompressed under `"auto"`, compressed under explicit `"bc7"`.
  for h, w in ((64, 64), (128, 64), (16, 16)):
    tiny = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    tiny[..., 3] = 255
    assert tex_uploader.host_texture(tiny, srgb=True, storage=auto, device=CPU).texels.compression == "none"
    explicit = tex_uploader.host_texture(tiny, srgb=True, storage=TextureStorage(compression="bc7"), device=CPU)
    assert explicit.texels.compression == "bc7"

  # 6. Non-PoT >= 128 -> uncompressed.
  non_pot = rng.integers(0, 256, size=(192, 192, 4), dtype=np.uint8)
  non_pot[..., 3] = 255
  assert tex_uploader.host_texture(non_pot, srgb=True, storage=auto, device=CPU).texels.compression == "none"

  # 7. 1-ch greyscale sRGB (R==G==B, A==255) -> uncompressed under `"auto"`.
  gray_ch = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  gray_srgb = np.stack([gray_ch, gray_ch, gray_ch, np.full_like(gray_ch, 255)], axis=-1)
  ht_gray = tex_uploader.host_texture(gray_srgb, srgb=True, storage=auto, device=CPU)
  assert ht_gray.texels.compression == "none"
  assert ht_gray.texels.shape == (128, 128, 1)

  # 8. 3-ch uncorrelated linear ORM -> uncompressed under `"auto"`.
  orm = np.full((128, 128, 4), 255, dtype=np.uint8)
  orm[..., 0] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  orm[..., 1] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  orm[..., 2] = rng.integers(0, 256, size=(128, 128), dtype=np.uint8)
  assert tex_uploader.host_texture(orm, srgb=False, storage=auto, device=CPU).texels.compression == "none"

  # 9. Packed RGBA with varying alpha cutout -> uncompressed under `"auto"`.
  cutout = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  cutout[..., 3] = np.where(cutout[..., 3] > 128, 255, 0).astype(np.uint8)
  assert tex_uploader.host_texture(cutout, srgb=True, storage=auto, device=CPU).texels.compression == "none"

  # 10. HDR float16 -> uncompressed under `"auto"` and explicit `"bc7"`.
  hdr = (rng.random((128, 128, 4)) * 4.0).astype(np.float16)
  assert tex_uploader.host_texture(hdr, srgb=False, storage=auto, device=CPU).texels.compression == "none"
  assert (
    tex_uploader.host_texture(hdr, srgb=False, storage=TextureStorage(compression="bc7"), device=CPU).texels.compression
    == "none"
  )

  # 11. BORDER address mode -> uncompressed.
  border = (wp.TextureAddressMode.BORDER, wp.TextureAddressMode.BORDER)
  assert tex_uploader.host_texture(albedo, srgb=True, address=border, storage=auto, device=CPU).texels.compression == "none"


def test_zero_silent_bypass_explicit_bc_fails_loudly_on_cpu() -> None:
  """`"auto"` cleanly adapts to uncompressed on CPU, while explicit `"bc7"` raises `ValueError`
  across `TextureStorage.on`, `host_texture`, and `rw.upload`."""
  # `"auto"` and `"none"` succeed cleanly on CPU.
  assert TextureStorage(compression="auto").on(srgb8=False).compression == "none"
  assert TextureStorage(compression="none").on(srgb8=False).compression == "none"

  rng = np.random.default_rng(5)
  img = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  img[..., 3] = 255
  ht_auto = tex_uploader.host_texture(img, srgb=True, storage=TextureStorage(compression="auto"), device=CPU)
  assert ht_auto.texels.compression == "none"

  # Explicit GPU compression MUST fail loudly on CPU.
  ts = TextureStorage(compression="bc7")
  with pytest.raises(ValueError, match="requires a CUDA device"):
    ts.on(srgb8=False)
  with pytest.raises(ValueError, match="requires a CUDA device"):
    tex_uploader.host_texture(img, srgb=True, storage=ts, device=CPU)

  # `rw.upload` on CPU fails loudly even on a 0-texture scene when explicit BC is requested.
  b = rw.SceneBuilder()
  verts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
  tris = np.array([[0, 1, 2]], dtype=np.int32)
  b.add_instance("mesh", mesh=b.add_mesh(verts, tris), material=b.add_material(rw.Material()))
  scene = b.build()
  with pytest.raises(ValueError, match="requires a CUDA device"):
    rw.upload(scene, "cpu", options=rw.SceneOptions(textures=TextureStorage(compression="bc7")))
  # `"auto"` upload on CPU succeeds cleanly.
  gpu = rw.upload(scene, "cpu", options=rw.SceneOptions(textures=TextureStorage(compression="auto")))
  assert gpu.textures


def test_texture_uploader_bounds_pending_device_blocks(monkeypatch: pytest.MonkeyPatch) -> None:
  """`TextureUploader` only retains device-backed BC blocks (never host arrays) and drains oldest
  entries via `wp.synchronize_event` as soon as `_MAX_PENDING_DEVICE_BYTES` is exceeded."""
  recorded_events: list[int] = []
  synced_events: list[int] = []
  counter = [0]

  class _FakeStream:
    def record_event(self) -> int:
      assert tex_uploader._BC_ENCODE_LOCK.locked(), "record_event must hold _BC_ENCODE_LOCK"
      counter[0] += 1
      recorded_events.append(counter[0])
      return counter[0]

  fake_stream = _FakeStream()
  fake_cuda_dev = SimpleNamespace(is_cuda=True)

  def _spy_sync_event(ev: int) -> None:
    assert not tex_uploader._BC_ENCODE_LOCK.locked(), "synchronize_event must run outside _BC_ENCODE_LOCK"
    synced_events.append(ev)

  monkeypatch.setattr(wp, "get_stream", lambda _d: fake_stream)
  monkeypatch.setattr(wp, "synchronize_event", _spy_sync_event)
  monkeypatch.setattr(wp, "synchronize_stream", lambda _s: None)
  monkeypatch.setattr(tex_uploader, "_texture", lambda host, dev: SimpleNamespace(host=host))
  monkeypatch.setattr(tex_uploader.bake_cache, "register_texture", lambda tex, _digest: tex)
  # Set a tight budget so 2 textures stay in-flight and the 3rd drains the 1st.
  per_tex_bytes = tex_cache.compressed_chain_bytes("bc7", 16, 16)  # 336 B
  monkeypatch.setattr(tex_uploader, "_MAX_PENDING_DEVICE_BYTES", per_tex_bytes * 2)

  uploader = tex_uploader.TextureUploader(cast("wp.Device", fake_cuda_dev))

  # Warm-cache host `np.ndarray` BC levels must NOT enter `_pending_device` or record events.
  host_bc = [np.zeros(tex_cache.compressed_level_bytes("bc7", s, s), dtype=np.uint8) for s in (16, 8, 4)]
  host_tex = tex_uploader.HostTexture(
    host_bc,
    tex_cache.TexelFile("aaaa0000", (16, 16, 4), "uint8", True, (0, 0), "bc7"),
    0,
  )
  uploader.add(host_tex)
  assert len(uploader._pending_device) == 0
  assert recorded_events == []

  # Cold-cache device `wp.array` BC blocks drain promptly once budget is exceeded.
  for i in range(4):
    dev_bc = [wp.zeros((s // 4, (s // 4) * 4), dtype=wp.uint32, device="cpu") for s in (16, 8, 4)]
    ht = tex_uploader.HostTexture(
      dev_bc,
      tex_cache.TexelFile(f"bbbb000{i}", (16, 16, 4), "uint8", True, (0, 0), "bc7"),
      0,
    )
    uploader.add(ht)

  assert recorded_events == [1, 2, 3, 4]
  # After 4 additions with budget = 2 textures, events 1 and 2 were drained immediately!
  assert synced_events == [1, 2]
  assert len(uploader._pending_device) == 2
  assert uploader._pending_device_bytes == per_tex_bytes * 2

  uploader.finish()
  assert len(uploader._pending_device) == 0
  assert uploader._pending_device_bytes == 0


def test_compressed_prepare_u8_device_flat_pins_lifetime() -> None:
  """`_prepare_u8_device_flat` keeps the contiguous buffer alive so subsequent allocations cannot
  reuse its memory while async BC encoders read it."""
  img = wp.full((4, 4, 4), 42, dtype=wp.uint8, device="cpu")
  sliced = img[:, :2, :]  # non-contiguous -> allocates temporary contiguous copy
  flat, h, w, c, dev = _prepare_u8_device_flat(sliced, 3, device="cpu")
  assert (h, w, c) == (4, 2, 4)
  assert dev == CPU
  assert flat._ref is not None

  clobber = wp.full((32,), 99, dtype=wp.uint8, device="cpu")
  assert flat.ptr != clobber.ptr
  np.testing.assert_array_equal(flat.numpy(), np.full(32, 42, dtype=np.uint8))

  # End-to-end encode on non-contiguous views produces valid packed blocks.
  bc4 = encode_level_gpu(sliced[:, :, 0], "bc4", device="cpu")
  bc7 = encode_level_gpu(sliced, "bc7", device="cpu")
  assert bc4.shape == (1, 2)
  assert bc7.shape == (1, 4)
