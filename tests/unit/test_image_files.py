"""Image files and texels: PNG, HDR, EXR, sky maps, half floats."""

from __future__ import annotations

import builtins
import dataclasses
import importlib.util
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from PIL import Image

import raywarp as rw
from raywarp.core.pipeline.platform.kept import Kept
from raywarp.core.pipeline.textures import dynamic, pool
from raywarp.core.post.grading.lut import MAX_CUBE_FILE_BYTES, load_cube_lut
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.images import decode as img_decode
from raywarp.scene.images import exr, hdr, latlong
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.images.mips import _encode_color, linear_to_srgb_u8
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import _validate_scene
from raywarp.scene.model.tables import Images
from raywarp.scene.model.types import PixelType


def _write_tiny_png(path: Path) -> Path:
  Image.fromarray(np.full((4, 4, 3), 180, dtype=np.uint8), mode="RGB").save(path)
  return path


def test_texture_pool_preserves_float16_for_float_data_and_signed_normal_maps() -> None:
  """Non-color TexturePool recipes with float sources stay float16 instead of clipping to uint8."""
  sb = SceneBuilder()
  # Signed tangent-space normal map with negative X/Y components + high precision values.
  signed_nrm = np.array(
    [
      [[-0.6, -0.8, 0.0], [0.25, -0.5, 0.829]],
      [[0.1234, 0.5678, 0.8139], [-0.9, 0.1, 0.424]],
    ],
    dtype=np.float32,
  )
  tex_id = sb.add_texture(signed_nrm, colorspace=ColorSpace.LIN_REC709)
  scene = sb.build()

  tp = pool.TexturePool(scene, LoadReport(), kept=Kept(), device=wp.get_device("cpu"))
  recipe = (
    pool.Channel(tex_id, 0),
    pool.Channel(tex_id, 1, invert=True),
    pool.Channel(tex_id, 2),
    pool.ONE,
  )
  req = pool._Request(recipe=recipe, color=False, red_range=False, normal="length")
  texels, srgb, _ = tp._texels(req)

  assert srgb is False
  assert texels.dtype == np.float16
  # Rows are vertically flipped by _resampled; verify negative X and 1 - (-0.8) = 1.8 survive.
  np.testing.assert_allclose(texels[1, 0, 0], -0.6, atol=2e-3)
  np.testing.assert_allclose(texels[1, 0, 1], 1.8, atol=2e-3)
  np.testing.assert_allclose(texels[0, 0, 0], 0.1234, atol=2e-3)

  # Full pool build/finish succeeds on CPU with float16 normal map.
  core_id = tp.get(recipe, color=False, normal="length")
  tp.finish()
  assert core_id >= 1 and len(tp.textures) > core_id


def test_png_l_and_rgb_trns_transparency_and_wide_grey_modes(tmp_path: Path) -> None:
  """L+tRNS promotes to LA, RGB+tRNS promotes to RGBA, and I;16S/I;16N are wide grey."""
  assert "I;16S" in img_decode._WIDE_GREY
  assert "I;16N" in img_decode._WIDE_GREY
  assert img_decode._pil_channels("L", True) == (2, "LA")
  assert img_decode._pil_channels("RGB", True) == (4, "RGBA")
  assert img_decode._pil_channels("L", False) == (1, "L")
  assert img_decode._pil_channels("RGB", False) == (4, "RGB")

  # L + tRNS PNG
  l_path = tmp_path / "l_trns.png"
  Image.fromarray(np.array([[10, 200], [50, 10]], dtype=np.uint8), mode="L").save(l_path, format="PNG", transparency=10)
  src_l = img_decode.ImageSource(path=str(l_path), transfer="linear")
  info_l = img_decode.probe(src_l)
  assert info_l.channels == 2 and info_l.error == ""
  px_l, err_l = img_decode.decode_base(src_l, info_l)
  assert err_l == "" and px_l.shape == (2, 2, 2)
  np.testing.assert_array_equal(px_l[..., 1], [[0, 255], [255, 0]])

  # RGB + tRNS PNG
  rgb_path = tmp_path / "rgb_trns.png"
  rgb = np.array([[[10, 20, 30], [40, 50, 60]], [[70, 80, 90], [10, 20, 30]]], dtype=np.uint8)
  Image.fromarray(rgb, mode="RGB").save(rgb_path, format="PNG", transparency=(10, 20, 30))
  src_rgb = img_decode.ImageSource(path=str(rgb_path), transfer="srgb")
  info_rgb = img_decode.probe(src_rgb)
  assert info_rgb.channels == 4 and info_rgb.error == ""
  px_rgb, err_rgb = img_decode.decode_base(src_rgb, info_rgb)
  assert err_rgb == "" and px_rgb.shape == (2, 2, 4)
  np.testing.assert_array_equal(px_rgb[..., 3], [[0, 255], [255, 0]])


def test_hdr_trailing_format_whitespace_exposure_blank_lines_and_flat_0202(tmp_path: Path) -> None:
  """HDR reader strips FORMAT=, applies accumulated EXPOSURE=, skips extra blank lines, accepts
  multi-space resolution lines, and decodes flat scanlines starting with R=2, G=2, B<128."""
  # Flat scanline of width 8 whose first pixel is [2, 2, 10, 128] (B=10 < 128, (10<<8)|128 != 8).
  flat_scanline = np.zeros((1, 8, 4), dtype=np.uint8)
  flat_scanline[0, 0] = [2, 2, 10, 128]
  flat_scanline[0, 1:] = [128, 64, 32, 129]  # scale = 2^(129-136) = 2^-7
  header = b"#?RADIANCE\r\nFORMAT=32-bit_rle_rgbe   \r\nEXPOSURE=2.0\r\nEXPOSURE= 0.25 \r\n\r\n\r\n-Y   1   +X   8  \r\n"
  p = tmp_path / "quirky.hdr"
  p.write_bytes(header + flat_scanline.tobytes())

  assert hdr.size(str(p)) == (1, 8)
  got = hdr.read_hdr(p)
  assert got.shape == (1, 8, 3) and got.dtype == np.float32
  # Combined exposure = 2.0 * 0.25 = 0.5 -> dividing by 0.5 multiplies radiance by 2.0.
  exp0 = np.array([2, 2, 10], np.float32) * np.ldexp(1.0, 128 - 136) / 0.5
  exp1 = np.array([128, 64, 32], np.float32) * np.ldexp(1.0, 129 - 136) / 0.5
  np.testing.assert_allclose(got[0, 0], exp0, rtol=1e-6)
  np.testing.assert_allclose(got[0, 1], exp1, rtol=1e-6)


def test_exr_zero_channels_raises_clean_value_error(monkeypatch: pytest.MonkeyPatch) -> None:
  """0-channel EXR raises clean ValueError instead of crashing inside np.stack([])."""
  monkeypatch.setattr(exr, "_require", lambda: None)

  class _FakeBox:
    min = SimpleNamespace(x=0, y=0)
    max = SimpleNamespace(x=3, y=3)

  class _FakeInputFile:
    def __init__(self, _src: object) -> None:
      pass

    def header(self) -> dict[str, object]:
      return {"dataWindow": _FakeBox(), "channels": {}}

    def close(self) -> None:
      pass

  class _FakeFile:
    def __init__(self, _src: object, separate_channels: bool = True) -> None:
      del separate_channels
      self.parts = [SimpleNamespace(channels={})]

    def __enter__(self) -> _FakeFile:
      return self

    def __exit__(self, *_: object) -> None:
      pass

  fake_mod = SimpleNamespace(InputFile=_FakeInputFile, File=_FakeFile)
  monkeypatch.setitem(__import__("sys").modules, "OpenEXR", fake_mod)
  with pytest.raises(ValueError, match="no channels"):
    exr.read_header("empty.exr")
  with pytest.raises(ValueError, match="no channels"):
    exr.decode("empty.exr")


def test_dynamic_pack_f16_clamps_hdr_values() -> None:
  """_pack_f16 clamps float32 inputs > 65504 to finite float16 instead of overflowing to +/-inf."""
  dev = wp.get_device("cpu")
  src_np = np.array([[[1e6, -1e6, 12.5, 1.0]]], dtype=np.float32)
  src = wp.array(src_np, dtype=wp.vec4, device=dev)
  dst = wp.zeros((1, 1), dtype=wp.vec4h, device=dev)
  wp.launch(dynamic._pack_f16, dim=(1, 1), inputs=[src], outputs=[dst], device=dev)
  out = dst.numpy()[0, 0]
  assert np.all(np.isfinite(out))
  np.testing.assert_allclose(out, [65504.0, -65504.0, 12.5, 1.0], rtol=1e-3)


def test_rayw_images_validation_rejects_excessive_mip_levels() -> None:
  """Validate_scene rejects malformed Images.levels > max(w, h).bit_length() immediately."""
  sb = SceneBuilder()
  sb.add_image(np.zeros((4, 4, 4), dtype=np.uint8))
  scene = sb.build()
  bad_imgs = dataclasses.replace(scene.images, levels=np.array([10_000_000], dtype=np.int32))
  bad_scene = dataclasses.replace(scene, images=bad_imgs)
  with pytest.raises(ValueError, match="invalid image metadata"):
    _validate_scene(bad_scene)


def test_exr_two_channel_rg_order() -> None:
  """2-channel EXRs with R and G keep R before G instead of alphabetical ['G', 'R']."""
  assert exr._selected(["G", "R"]) == ["R", "G"]
  assert exr._selected(["uv.G", "uv.R"]) == ["uv.R", "uv.G"]


def test_hdr_rle_roundtrip(tmp_path: Path) -> None:
  """Pre-allocated scanline RLE decoding matches exact RGBE values (both runs and literals)."""
  w, h = 16, 4
  header = f"#?RADIANCE\nFORMAT=32-bit_rle_rgbe\n\n-Y {h} +X {w}\n".encode()
  body = bytearray()
  # Row pattern: 8 repeated values (RLE run) + 8 literal values per channel.
  expected_rgbe = np.zeros((h, w, 4), np.uint8)
  for y in range(h):
    body += bytes((2, 2, (w >> 8) & 0xFF, w & 0xFF))
    for c in range(4):
      run_val = (100 + 10 * y + c) if c < 3 else 128
      lits = [(120 + i + y + c) if c < 3 else 128 for i in range(8)]
      expected_rgbe[y, :8, c] = run_val
      expected_rgbe[y, 8:, c] = lits
      body += bytes((128 + 8, run_val, 8, *lits))
  p = tmp_path / "test.hdr"
  p.write_bytes(header + bytes(body))
  got = hdr.read_hdr(p)
  exp_scale = np.ldexp(1.0, expected_rgbe[..., 3].astype(np.int32) - 136).astype(np.float32)
  expected = expected_rgbe[..., :3].astype(np.float32) * exp_scale[..., None]
  np.testing.assert_allclose(got, expected, rtol=1e-6)


def test_latlong_extract_lobes_skips_rejected_wide_peak() -> None:
  """Extract_lobes masks a rejected wide bright region and still extracts a compact lobe."""
  h, w = 64, 128
  img = np.full((h, w, 3), 0.2, np.float32)
  dirs = latlong.latlong_directions(h, w)
  # Huge bright patch (radius 30 deg > LOBE_MAX_ANGLE=18 deg) with peak 80.
  wide_dir = np.array([1.0, 0.0, 0.0])
  img[dirs @ wide_dir > math.cos(math.radians(30.0))] = 80.0
  # Compact bright lobe on the opposite hemisphere (radius 4 deg, peak 60) -> qualifies!
  compact_dir = np.array([-1.0, 0.0, 0.0])
  img[dirs @ compact_dir > math.cos(math.radians(4.0))] = 60.0

  _, lobes = latlong.extract_lobes(img, max_lobes=2)
  assert len(lobes) == 1
  assert float(lobes[0].direction @ compact_dir) > 0.99


def test_images_level_slices_exact_byte_range() -> None:
  """Images.level() slices blob[offset : offset + total_nbytes] so unaligned tails don't fail."""
  arr = np.array([[[1.0, 2.0, 3.0, 4.0]]], np.float32)
  # Append 1 trailing unaligned byte to the blob.
  blob = np.concatenate([np.frombuffer(arr.tobytes(), np.uint8), np.array([0], np.uint8)])
  tbl = Images.from_columns(
    {
      "width": np.array([1], np.int32),
      "height": np.array([1], np.int32),
      "channels": np.array([4], np.uint8),
      "pixel": np.array([int(PixelType.F32)], np.uint8),
      "levels": np.array([1], np.uint8),
      "offset": np.array([0], np.int64),
      "digest": np.zeros((1, 16), np.uint8),
      "data": blob,
    },
    {"paths": ["test"]},
  )
  np.testing.assert_array_equal(tbl.level(0), arr)


def test_latlong_extract_sun_conserves_energy_per_channel() -> None:
  """`extract_lobes` clamps replacement fill to `min(rgb, fill)` so a saturated red peak on a blue
  sky injects zero spurious green/blue energy."""
  h, w = 64, 128
  img = np.zeros((h, w, 3), dtype=np.float32)
  img[..., 2] = 2.0  # blue sky
  img[30:32, 62:64, 0] = 800.0  # pure red sun (G=0, B=0 inside disc!)
  img[30:32, 62:64, 2] = 0.0
  omega = latlong.texel_solid_angles(h, w)
  orig_power = (img.astype(np.float64) * omega[..., None]).sum(axis=(0, 1))
  rem, lobes = latlong.extract_lobes(img, max_lobes=1)
  assert len(lobes) == 1
  rem_power = (rem.astype(np.float64) * omega[..., None]).sum(axis=(0, 1))
  np.testing.assert_allclose(rem_power + lobes[0].irradiance, orig_power, rtol=1e-5, atol=1e-6)
  assert float(rem[30, 62, 2]) == 0.0


def test_texture_float16_sanitizes_nan_inf_and_clamps() -> None:
  """To_float16 sanitizes NaN/Inf and clamps float32 values to [-65504, 65504]."""
  from raywarp.core.pipeline.textures import formats

  raw = np.array([[[float("nan"), float("inf"), float("-inf"), 1e9], [-1e9, 0.5, 65504.0, -65504.0]]], dtype=np.float32)
  f16 = formats.to_float16(raw)
  assert f16.dtype == np.float16
  assert np.all(np.isfinite(f16))
  np.testing.assert_allclose(f16[0, 0], [0.0, 65504.0, -65504.0, 65504.0])
  np.testing.assert_allclose(f16[0, 1], [-65504.0, 0.5, 65504.0, -65504.0])


def test_missing_openexr_and_pil_raise_import_error_loudly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  exr_path = tmp_path / "env.exr"
  exr_path.write_bytes(b"\x76\x2f\x31\x01")  # EXR magic header
  png_path = _write_tiny_png(tmp_path / "albedo.png")

  # Missing OpenEXR raises ImportError in exr._require, decode.probe, and decode.decode_base.
  real_find_spec = importlib.util.find_spec
  monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "OpenEXR" else real_find_spec(name, *a))
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    exr.read_header(str(exr_path))
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    exr.decode(str(exr_path))
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    img_decode.probe(img_decode.ImageSource(path=str(exr_path)))
  fake_info = img_decode.ImageInfo(width=2, height=2, channels=4, pixel=rw.scene.PixelType.F32)
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    img_decode.decode_base(img_decode.ImageSource(path=str(exr_path)), fake_info)

  # Missing PIL raises ImportError (never swallowed into 1x1 mid-grey) in probe and decode_base.
  monkeypatch.undo()
  real_import = builtins.__import__

  def _no_pil(name: str, *args: object, **kwargs: object) -> object:
    if name == "PIL" or name.startswith("PIL."):
      raise ModuleNotFoundError("No module named 'PIL'", name="PIL")
    return real_import(name, *args, **kwargs)  # pyrefly: ignore[bad-argument-type]

  monkeypatch.setattr(builtins, "__import__", _no_pil)
  with pytest.raises(ImportError, match="PIL"):
    img_decode.probe(img_decode.ImageSource(path=str(png_path)))
  u8_info = img_decode.ImageInfo(width=4, height=4, channels=4, pixel=rw.scene.PixelType.U8)
  with pytest.raises(ImportError, match="PIL"):
    img_decode.decode_base(img_decode.ImageSource(path=str(png_path)), u8_info)

  # Corrupt/missing files still degrade gracefully (OSError/ValueError) when decoders exist.
  monkeypatch.undo()
  missing_info = img_decode.probe(img_decode.ImageSource(path=str(tmp_path / "does_not_exist.png")))
  assert missing_info.error
  assert (missing_info.width, missing_info.height) == (1, 1)


@pytest.mark.parametrize("dtype", [np.float16, np.float32, np.float64])
def test_linear_to_srgb_u8_sanitizes_nan_and_inf(dtype: type[np.floating]) -> None:
  """`linear_to_srgb_u8` and `_encode_color` sanitize NaN/+Inf/-Inf instead of raising `IndexError:
  index -2147483648 is out of bounds`."""
  vals = np.array([np.nan, -np.inf, -0.5, 0.0, 0.5, 1.0, 2.0, np.inf], dtype=dtype)
  out = linear_to_srgb_u8(vals)
  assert out.dtype == np.uint8
  assert out[0] == 0
  assert out[1] == 0
  assert out[2] == 0
  assert out[3] == 0
  assert 180 <= int(out[4]) <= 190
  assert out[5] == 255
  assert out[6] == 255
  assert out[7] == 255

  enc_lin = _encode_color(vals.astype(np.float32), "linear")
  assert enc_lin.dtype == np.uint8
  assert enc_lin[0] == 0 and enc_lin[7] == 255


def test_load_cube_lut_rejects_oversized_file(tmp_path: Path) -> None:
  """`load_cube_lut` fails fast with `ValueError` for files exceeding `MAX_CUBE_FILE_BYTES`."""
  big = tmp_path / "huge.cube"
  with big.open("wb") as f:
    f.truncate(MAX_CUBE_FILE_BYTES + 1)
  with pytest.raises(ValueError, match="too large"):
    load_cube_lut(big)
