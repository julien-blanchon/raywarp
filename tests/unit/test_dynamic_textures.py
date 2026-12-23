"""CPU unit and render tests for runtime GPU-tensor textures (`DynamicTexture`)."""

from __future__ import annotations

import gc
from typing import Final, Literal

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import TexRole
from raywarp.core.pipeline.textures.dynamic import DynamicTexture, DynamicTextureBank
from raywarp.core.pipeline.textures.formats import level_shapes
from raywarp.core.trace import omm_sources
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.material import Material, RaywarpExt
from raywarp.scene.model.types import AlphaMode, InstanceKind, Slot, TextureRef


def test_dynamic_texture_layouts_dtypes_and_immutable_handle() -> None:
  tex = DynamicTexture(8, 6, dtype="uint8", srgb=False, mipmaps=True, device="cpu")
  orig_handle = tex.tex_handle
  assert tex.num_mip_levels == 4  # 8x6 -> 4x3 -> 2x1 -> 1x1

  # HWC uint8 4-channel update
  hwc4 = np.zeros((6, 8, 4), dtype=np.uint8)
  hwc4[..., 0] = 200
  hwc4[..., 1] = 100
  hwc4[..., 2] = 50
  hwc4[..., 3] = 255
  tex.update(wp.array(hwc4, dtype=wp.uint8, device="cpu"))
  assert tex.tex_handle == orig_handle
  # Level 0 and coarsest 1x1 mip level should match uniform color
  np.testing.assert_allclose(tex._linear[0].numpy()[0, 0], [200 / 255, 100 / 255, 50 / 255, 1.0], atol=1e-4)
  np.testing.assert_allclose(tex._linear[-1].numpy()[0, 0], [200 / 255, 100 / 255, 50 / 255, 1.0], atol=1e-3)

  # CHW float32 3-channel update with flip_y
  chw3 = np.zeros((3, 6, 8), dtype=np.float32)
  chw3[0, 0, :] = 1.0  # top row red
  chw3[1, -1, :] = 1.0  # bottom row green
  tex.update(wp.array(chw3, dtype=wp.float32, device="cpu"), layout="chw", flip_y=True)
  assert tex.tex_handle == orig_handle
  lin0 = tex._linear[0].numpy()
  np.testing.assert_allclose(lin0[0, 0], [0.0, 1.0, 0.0, 1.0], atol=1e-4)
  np.testing.assert_allclose(lin0[-1, 0], [1.0, 0.0, 0.0, 1.0], atol=1e-4)

  # 2D grayscale float16 update
  gray = np.full((6, 8), 0.5, dtype=np.float16)
  tex.update(wp.array(gray, dtype=wp.float16, device="cpu"))
  assert tex.tex_handle == orig_handle
  np.testing.assert_allclose(tex._linear[0].numpy()[0, 0], [0.5, 0.5, 0.5, 1.0], atol=1e-3)

  # Vector array (vec3) update
  vec3_img = np.tile(np.array([0.2, 0.4, 0.8], dtype=np.float32), (6, 8, 1))
  tex.update(wp.array(vec3_img, dtype=wp.vec3, device="cpu"))
  assert tex.tex_handle == orig_handle
  np.testing.assert_allclose(tex._linear[0].numpy()[0, 0], [0.2, 0.4, 0.8, 1.0], atol=1e-4)


def test_dynamic_texture_odd_mips_linear_average() -> None:
  tex = DynamicTexture(5, 3, dtype="float32", srgb=False, mipmaps=True, device="cpu")
  img = np.zeros((3, 5, 4), dtype=np.float32)
  img[..., 0] = np.linspace(0.0, 1.0, 5, dtype=np.float32)[None, :]
  img[..., 3] = 1.0
  tex.update(wp.array(img, dtype=wp.float32, device="cpu"))
  # Full-extent area box filter preserves exact mean at the 1x1 mip level!
  np.testing.assert_allclose(tex._linear[-1].numpy()[0, 0, 0], float(img[..., 0].mean()), atol=1e-4)


def test_dynamic_texture_live_render_and_omm_exclusion() -> None:
  sb = SceneBuilder()
  pts = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], dtype=np.float32)
  tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  uvs = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], dtype=np.float32)
  mesh = sb.add_mesh(pts, tris, uvs=uvs)
  # Base color + opacity cutout textures (non-uniform so constant folding keeps GPU slots).
  tex_img = np.full((8, 8, 4), [255, 0, 0, 255], dtype=np.uint8)
  tex_img[0, 0] = [254, 0, 0, 255]
  tex_id = sb.add_texture(tex_img, colorspace=ColorSpace.SRGB_REC709)
  op_img = np.full((8, 8, 4), [200, 200, 200, 255], dtype=np.uint8)
  op_img[0, 0] = [199, 199, 199, 255]
  op_id = sb.add_texture(op_img, colorspace=ColorSpace.DATA)
  mat = sb.add_material(
    Material(
      base_color=(1.0, 1.0, 1.0),
      ext=RaywarpExt(alpha_mode=AlphaMode.MASK, alpha_cutoff=0.5),
    )
    .with_texture(Slot.BASE_COLOR, TextureRef(tex_id))
    .with_texture(Slot.GEOMETRY_OPACITY, TextureRef(op_id))
  )
  sb.add_instance(InstanceKind.MESH, mesh=mesh, material=mat, xform=np.eye(4, dtype=np.float32))
  host = sb.build()
  gpu = rw.upload(host, device="cpu")

  # Before marking opacity texture dynamic, OMM source is valid
  ht_static = omm_sources.host_tables(gpu)
  assert omm_sources.source_of(ht_static, 0) is not None

  mat_tex = gpu.tables["material.texture"].numpy()
  color_slot = int(mat_tex[0, 0, int(TexRole.RGB)])
  opacity_slot = int(mat_tex[0, 0, int(TexRole.OPACITY)])
  assert color_slot > 0 and opacity_slot > 0

  bank = DynamicTextureBank(gpu)
  _, dyn_color = bank.add("albedo", 8, 8, dtype="uint8", srgb=True, slot=color_slot)
  _, dyn_op = bank.add("opacity", 8, 8, dtype="uint8", srgb=False, slot=opacity_slot)

  # After registering opacity_slot as dynamic, static OMM baking must exclude it!
  ht_dyn = omm_sources.host_tables(gpu)
  assert omm_sources.source_of(ht_dyn, 0) is None

  # Seed both textures: bright red & fully opaque
  dyn_color.update(wp.array(np.full((8, 8, 4), [255, 0, 0, 255], dtype=np.uint8), dtype=wp.uint8, device="cpu"))
  dyn_op.update(wp.array(np.full((8, 8, 4), [255, 255, 255, 255], dtype=np.uint8), dtype=wp.uint8, device="cpu"))

  cam = rw.CameraSpec(fovy=60.0)
  settings = rw.RenderSettings(outputs=rw.Outputs.of("rgb"))
  settings = settings.replace(**{"surfaces.shading": "unlit"})
  with rw.Renderer(gpu, nworld=1, cameras=[cam], resolution=(16, 16), settings=settings) as r:
    # Camera at (0, 0, 2) looking down -Z at quad on z=0
    r.camera_pose.assign(np.array([[[0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 1.0]]], dtype=np.float32))
    out1 = r.render()
    assert out1.rgb is not None
    rgb1 = out1.rgb.numpy()[0, 0, 8, 8, :3].copy()
    assert rgb1[0] > 180 and rgb1[1] < 40 and rgb1[2] < 40

    # Update live texture in place to bright green without recreating renderer or tex handle
    h_before = dyn_color.tex_handle
    bank.update("albedo", wp.array(np.full((8, 8, 4), [0, 255, 0, 255], dtype=np.uint8), dtype=wp.uint8, device="cpu"))
    assert dyn_color.tex_handle == h_before

    out2 = r.render()
    assert out2.rgb is not None
    rgb2 = out2.rgb.numpy()[0, 0, 8, 8, :3].copy()
    assert rgb2[1] > 180 and rgb2[0] < 40 and rgb2[2] < 40


def test_dynamic_texture_validation_errors() -> None:
  tex = DynamicTexture(4, 4, device="cpu")
  with pytest.raises(TypeError):
    tex.update(np.zeros((4, 4, 4), dtype=np.uint8))  # raw numpy rejected (expects wp.array or torch.Tensor)
  with pytest.raises(ValueError):
    tex.update(wp.zeros((8, 8, 4), dtype=wp.uint8, device="cpu"))


DEVICE: Final = wp.get_device()
CUDA: Final = pytest.mark.skipif(not DEVICE.is_cuda, reason="the texture unit's sRGB decode needs CUDA")
WRAP: Final = (wp.TextureAddressMode.WRAP, wp.TextureAddressMode.WRAP)
# (texture dtype, sRGB color, source dtype) of each kind of dynamic texture.
KINDS: Final[dict[str, tuple[Literal["uint8", "float16", "float32"], bool, type[np.generic]]]] = {
  "srgb_u8": ("uint8", True, np.uint8),
  "data_u8": ("uint8", False, np.uint8),
  "float16": ("float16", False, np.float16),
  "float32": ("float32", False, np.float32),
}


@wp.kernel
def _texel_centers(tex: wp.Texture2D, lod: float, out: wp.array2d[wp.vec4]) -> None:
  """`tex` read at the centre of every texel of the mip level of `out`'s shape."""
  y, x = wp.tid()
  u = (wp.float32(x) + 0.5) / wp.float32(out.shape[1])
  v = (wp.float32(y) + 0.5) / wp.float32(out.shape[0])
  out[y, x] = wp.texture_sample(tex, wp.vec2(u, v), dtype=wp.vec4, lod=lod)


def _srgb_decode(c: np.ndarray) -> np.ndarray:
  x = np.clip(c, 0.0, 1.0)
  return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _srgb_encode(x: np.ndarray) -> np.ndarray:
  x = np.clip(x, 0.0, 1.0)
  return np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def _area_mean(x: np.ndarray, w: int, h: int) -> np.ndarray:
  """A float64 (H, W, 4) level on (h, w) texels, each the mean of the source extent it covers."""
  for axis, n in ((0, h), (1, w)):
    m = x.shape[axis]
    lo = np.arange(n)[:, None] * m / n
    k = np.arange(m)[None, :]
    weights = np.clip(np.minimum(lo + m / n, k + 1) - np.maximum(lo, k), 0.0, None) * n / m
    x = np.moveaxis(np.tensordot(weights, np.moveaxis(x, axis, 0), axes=1), 0, axis)
  return x


def _linear_levels(tex: DynamicTexture, image: np.ndarray) -> list[np.ndarray]:
  """The linear float64 RGBA levels of `tex` after an update from (H, W, 4) `image`: 8-bit color
  decoded, then every mip level the area mean of the one above."""
  if image.dtype == np.uint8:
    unit = image / 255.0
    rgb = _srgb_decode(unit[..., :3]) if tex.srgb else unit[..., :3]
    levels = [np.concatenate([rgb, unit[..., 3:]], axis=-1)]
  else:
    levels = [image.astype(np.float64)]
  for w, h, _ in level_shapes(tex.width, tex.height)[1 : tex.num_mip_levels]:
    levels.append(_area_mean(levels[-1], w, h))
  return levels


def _sample_levels(tex: DynamicTexture) -> list[np.ndarray]:
  """Every mip level of `tex` read at its texel centres."""
  shapes = level_shapes(tex.width, tex.height)[: tex.num_mip_levels]
  out = []
  for lv, (w, h, _) in enumerate(shapes):
    res = wp.zeros((h, w), dtype=wp.vec4, device=tex.device)
    wp.launch(_texel_centers, dim=(h, w), inputs=[tex.texture, float(lv)], outputs=[res], device=tex.device)
    out.append(res.numpy().astype(np.float64))
  return out


def _assert_stored(tex: DynamicTexture, got: np.ndarray, want: np.ndarray) -> None:
  """`got` (read) equals linear `want` once stored as `tex` stores it: 8-bit codes within one
  code (sRGB-encoded color for an sRGB texture), float16 within one unit in the last place,
  float32 within float32 rounding, each plus the bilinear filter's error at a texel centre
  (1e-5 relative: the CPU sampler finds the centre in float32 on any side length)."""
  if tex.stored_dtype == "uint8":
    encode = _srgb_encode if tex.srgb else (lambda x: np.clip(x, 0.0, 1.0))
    want_codes = np.rint(np.concatenate([encode(want[..., :3]), np.clip(want[..., 3:], 0.0, 1.0)], axis=-1) * 255.0)
    got_codes = np.rint(np.concatenate([encode(got[..., :3]), got[..., 3:]], axis=-1) * 255.0)
    assert np.abs(got_codes - want_codes).max() <= 1.0
  elif tex.stored_dtype == "float16":
    want16 = np.clip(want, -65504.0, 65504.0).astype(np.float16)
    filter_error = 1e-5 * np.maximum(1.0, np.abs(want))
    assert np.all(np.abs(got - want16) <= np.spacing(np.abs(want16)).astype(np.float64) + filter_error)
  else:
    np.testing.assert_allclose(got, want, rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("mipmaps", [True, False])
@pytest.mark.parametrize("shape", [(1, 1), (13, 37), (64, 64)])
@pytest.mark.parametrize("kind", list(KINDS))
def test_dynamic_texture_reads_each_frame_and_its_linear_mips(kind: str, shape: tuple[int, int], mipmaps: bool) -> None:
  """Every level of a dynamic texture reads its last update's image, filtered in linear values
  (area means on odd sides) and stored as the texture stores it, through in-order, repeated and
  reversed updates on one texture handle (8-bit sRGB color is decoded by the texture unit on
  CUDA, stored as linear float16 elsewhere)."""
  dtype, srgb, source = KINDS[kind]
  h, w = shape
  rng = np.random.default_rng(5)
  if source == np.uint8:
    frames = [rng.integers(0, 256, (h, w, 4), dtype=np.uint8) for _ in range(3)]
  else:
    frames = [rng.uniform(0.0, 4.0, (h, w, 4)).astype(source) for _ in range(3)]
  tex = DynamicTexture(w, h, dtype=dtype, srgb=srgb, mipmaps=mipmaps, device=DEVICE)
  assert tex.texture.device == DEVICE
  assert tex.num_mip_levels == (len(level_shapes(w, h)) if mipmaps else 1)
  handle = tex.tex_handle
  for i in (0, 1, 2, 2, 1, 0):
    tex.update(wp.array(frames[i], device=DEVICE))
    for got, want in zip(_sample_levels(tex), _linear_levels(tex, frames[i]), strict=True):
      _assert_stored(tex, got, want)
    assert tex.tex_handle == handle


@CUDA
def test_cuda_dynamic_textures_are_freed() -> None:
  """Dropping dynamic textures frees their device memory (texture arrays and staging levels),
  8-bit sRGB ones included: making and dropping them again does not grow the device's use."""

  def cycle() -> None:
    texs = [DynamicTexture(512, 512, dtype=dtype, srgb=srgb, device=DEVICE) for dtype, srgb, _ in KINDS.values()]
    for tex in texs:
      tex.update(wp.zeros((512, 512, 4), dtype=wp.uint8, device=DEVICE))
    del texs, tex
    gc.collect()
    wp.synchronize_device(DEVICE)

  cycle()
  free = DEVICE.free_memory
  for _ in range(4):
    cycle()
  assert free - DEVICE.free_memory < 8 << 20
