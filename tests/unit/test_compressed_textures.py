"""Tests for pure-Python Warp GPU BC4/BC5/BC7 encoders, PSNR parity, CUDA codegen/NVRTC,
zero-round-trip `CompressedTexture2D` uploads, and `uploader.host_texture` device wiring."""

from __future__ import annotations

import math
import os
import tempfile
from typing import cast

import numpy as np
import pytest
import warp as wp
from fixtures import bc_decode
from warp._src.build import build_cuda
from warp._src.context import ModuleBuilder

from raywarp.core.pipeline.platform.device import DeviceCaps
from raywarp.core.pipeline.textures import compressed as bc
from raywarp.core.pipeline.textures import uploader as tex_uploader
from raywarp.core.pipeline.textures.formats import TextureStorage


def _psnr(ref: np.ndarray, test: np.ndarray) -> float:
  mse = float(np.mean((ref.astype(np.float64) - test.astype(np.float64)) ** 2))
  return 99.0 if mse <= 1e-12 else 10.0 * math.log10((255.0 * 255.0) / mse)


def _blocks_bytes(blocks: bc.BcDeviceBlocks) -> bc.BcBytes:
  return cast("bc.BcBytes", blocks.numpy().view(np.uint8).reshape(-1))


def _test_textures(h: int = 64, w: int = 64) -> dict[str, np.ndarray]:
  yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
  xx /= max(w - 1, 1)
  yy /= max(h - 1, 1)

  rgb = np.stack(
    [
      0.5 + 0.45 * np.sin(2.0 * np.pi * xx),
      0.5 + 0.45 * np.cos(2.0 * np.pi * yy),
      0.2 + 0.7 * (0.5 * xx + 0.5 * yy),
    ],
    axis=-1,
  )
  smooth = np.clip(np.round(np.concatenate([rgb, (0.3 + 0.6 * xx)[..., None]], axis=-1) * 255.0), 0, 255).astype(np.uint8)

  corr = np.stack([xx, 0.8 * xx + 0.1, 0.5 * xx + 0.2, 0.2 + 0.7 * xx], axis=-1)
  corr_u8 = np.clip(np.round(corr * 255.0), 0, 255).astype(np.uint8)

  iy, ix = np.mgrid[0:h, 0:w]
  chk2 = np.zeros((h, w, 4), dtype=np.uint8)
  m2 = ((iy // 2) + (ix // 2)) % 2 == 0
  chk2[m2] = [230, 40, 20, 255]
  chk2[~m2] = [20, 180, 240, 128]

  chk1 = np.zeros((h, w, 4), dtype=np.uint8)
  m1 = (iy + ix) % 2 == 0
  chk1[m1] = [240, 200, 30, 255]
  chk1[~m1] = [30, 50, 220, 255]

  alpha_cutout = smooth.copy()
  alpha_cutout[..., 3] = np.where((xx - 0.5) ** 2 + (yy - 0.5) ** 2 < 0.15, 255, 0).astype(np.uint8)

  nx = 0.6 * np.sin(2.0 * np.pi * xx)
  ny = 0.6 * np.cos(2.0 * np.pi * yy)
  nz = np.sqrt(np.maximum(1.0 - nx * nx - ny * ny, 0.0))
  norm_ref = np.stack([nx, ny, nz], axis=-1)
  norm_u8 = np.clip(np.round((norm_ref * 0.5 + 0.5) * 255.0), 0, 255).astype(np.uint8)

  return {
    "smooth": smooth,
    "corr": corr_u8,
    "chk2": chk2,
    "chk1": chk1,
    "alpha": alpha_cutout,
    "norm_u8": norm_u8,
    "norm_ref": norm_ref,
  }


def test_bc_encoders_reach_their_psnr() -> None:
  """BC4 / BC5 / BC7 across gradients, checkers, normal maps and alpha textures."""
  h, w = 64, 64
  tex = _test_textures(h, w)
  smooth = tex["smooth"]
  corr = tex["corr"]
  chk2 = tex["chk2"]
  chk1 = tex["chk1"]
  alpha_tex = tex["alpha"]
  norm_u8 = tex["norm_u8"]
  norm_ref = tex["norm_ref"]

  # BC4: > 48 dB PSNR.
  gray = smooth[..., 0]
  bc4_wp = _blocks_bytes(bc.encode_level_gpu(gray, "bc4", device="cpu"))
  assert _psnr(gray, bc_decode.decode_bc4(bc4_wp, h, w)) > 48.0

  # BC5: < 0.5 deg mean normal angular error.
  bc5_wp = _blocks_bytes(bc.encode_level_gpu(norm_u8[..., :2], "bc5", device="cpu"))
  dec_xy = bc_decode.decode_bc5(bc5_wp, h, w)
  dec_n = bc_decode.reconstruct_bc5_normal(dec_xy)
  mean_deg = float(np.degrees(np.arccos(np.clip(np.sum(norm_ref * dec_n, axis=-1), -1.0, 1.0))).mean())
  assert mean_deg < 0.5

  # BC7 Mode 6 + LS refinement: high PSNR across all RGBA patterns.
  for img, min_psnr in ((smooth, 36.0), (corr, 53.0), (chk2, 57.0), (chk1, 54.0), (alpha_tex, 35.0)):
    b_wp = _blocks_bytes(bc.encode_level_gpu(img, "bc7", device="cpu"))
    p_wp = _psnr(img, bc_decode.decode_bc7(b_wp, h, w))
    assert p_wp >= min_psnr


def test_warp_bc_edge_cases_and_device_array_inputs() -> None:
  """Warp BC encoders handle constant blocks, non-4-aligned edge clamping, 3-ch BC7, direct
  `wp.array` inputs, and > 4096-block chains identically to host inputs."""
  rng = np.random.default_rng(7)

  # A constant block decodes to its value.
  for val in (0, 1, 127, 128, 254, 255):
    c = np.full((8, 8, 4), val, dtype=np.uint8)
    np.testing.assert_array_equal(
      bc_decode.decode_bc4(_blocks_bytes(bc.encode_level_gpu(c, "bc4", device="cpu")), 8, 8), c[..., 0]
    )
    assert _psnr(c, bc_decode.decode_bc7(_blocks_bytes(bc.encode_level_gpu(c, "bc7", device="cpu")), 8, 8)) > 45.0

  # Non-4-aligned dimensions edge-clamp cleanly.
  for h, w in ((1, 1), (2, 3), (5, 7), (13, 19)):
    img = rng.integers(0, 256, size=(h, w, 4), dtype=np.uint8)
    assert _blocks_bytes(bc.encode_level_gpu(img[..., 0], "bc4", device="cpu")).size == bc.compressed_level_bytes("bc4", w, h)
    assert _blocks_bytes(bc.encode_level_gpu(img[..., :2], "bc5", device="cpu")).size == bc.compressed_level_bytes("bc5", w, h)
    assert _blocks_bytes(bc.encode_level_gpu(img, "bc7", device="cpu")).size == bc.compressed_level_bytes("bc7", w, h)

  # 3-channel input to BC7 implicitly supplies alpha = 255.
  img3 = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
  dec3 = bc_decode.decode_bc7(_blocks_bytes(bc.encode_level_gpu(img3, "bc7", device="cpu")), 32, 32)
  assert int(dec3[..., 3].min()) >= 254

  # Direct wp.array input matches NumPy input bit-for-bit across encode_chain_gpu.
  levels_np = [rng.integers(0, 256, size=(s, s, 4), dtype=np.uint8) for s in (32, 16, 8, 4)]
  levels_wp = [wp.array(lv, dtype=wp.uint8, device="cpu") for lv in levels_np]
  for fmt in bc.BC_FORMATS:
    out_np = bc.encode_chain_gpu(levels_np, fmt, device="cpu")
    out_wp = bc.encode_chain_gpu(levels_wp, fmt, device="cpu")
    for a, b in zip(out_np, out_wp, strict=True):
      np.testing.assert_array_equal(a.numpy(), b.numpy())

  # Large > 4096-block image (256x288 = 4608 blocks) encodes in a single 2D launch.
  ch, cw = 256, 288
  yy, xx = np.mgrid[0:ch, 0:cw].astype(np.float32)
  xx /= cw - 1
  yy /= ch - 1
  big = np.clip(np.round(np.stack([xx, yy, 0.5 * (xx + yy), 0.25 + 0.75 * xx], axis=-1) * 255.0), 0, 255).astype(np.uint8)
  big_blocks = bc.encode_level_gpu(big, "bc7", device="cpu")
  assert big_blocks.shape == (ch // 4, (cw // 4) * 4)
  assert _psnr(big, bc_decode.decode_bc7(_blocks_bytes(big_blocks), ch, cw)) > 37.0


def test_warp_bc_cuda_codegen_and_nvrtc() -> None:
  """All 3 BCn Warp kernels generate valid CUDA C++ and compile to sm_89 PTX via NVRTC."""
  wp.init()
  mod = wp.get_module(bc.__name__)
  opts = mod.resolve_options(wp.config, block_dim=256) | {"output_arch": 89, "block_dim": 256}
  cu_src = ModuleBuilder(mod, opts).codegen("cuda")
  for name in ("_encode_bc4_kernel", "_encode_bc5_kernel", "_encode_bc7_kernel"):
    assert name in cu_src

  # NVRTC compiles PTX even on CPU-only hosts when CUDA Toolkit is bundled with Warp.
  with tempfile.TemporaryDirectory() as td:
    cu_path = os.path.join(td, "bc.cu")
    ptx_path = os.path.join(td, "bc.ptx")
    with open(cu_path, "w", encoding="utf-8") as f:
      f.write(cu_src)
    build_cuda(cu_path, arch=89, output_path=ptx_path, pch_dir=None, config="release", use_precompiled_headers=False)
    assert os.path.getsize(ptx_path) > 10_000


def test_uploader_forwards_device_to_bc_encode_chain_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
  """`uploader.host_texture` passes `device` to `compressed.encode_chain_gpu` and keeps
  device-resident `wp.array` BC blocks with zero GPU->CPU->GPU round-trip."""
  fake_cuda_caps = DeviceCaps(
    alias="cuda:0",
    kind="cuda",
    arch=89,
    rt_cores=True,
    graphs=True,
    pinned=True,
    device_textures=True,
    parallel_launch=True,
    blackwell_rtx=False,
  )
  monkeypatch.setattr(tex_uploader, "device_caps", lambda _dev: fake_cuda_caps)
  seen_devices: list[object] = []
  orig_encode_chain_gpu = bc.encode_chain_gpu

  def _spy_encode_chain_gpu(levels: object, fmt: bc.BCFormat, *, device: wp.DeviceLike = None) -> list[bc.BcDeviceBlocks]:
    seen_devices.append(device)
    return orig_encode_chain_gpu(levels, fmt, device="cpu")  # type: ignore[arg-type]

  monkeypatch.setattr(bc, "encode_chain_gpu", _spy_encode_chain_gpu)
  dev = wp.get_device("cpu")
  rng = np.random.default_rng(19)
  img = rng.integers(0, 256, size=(128, 128, 4), dtype=np.uint8)
  img[..., 3] = 255
  ht = tex_uploader.host_texture(img, srgb=True, storage=TextureStorage(compression="auto"), device=dev)
  assert ht.texels.compression == "bc7"
  assert seen_devices == [dev]
  assert all(isinstance(lv, wp.array) and lv.dtype == wp.uint32 for lv in ht.levels)
