"""Tangent-space normal maps: the convention, strengths and flips, specular anti-aliasing,
validation, `.rayw`."""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import render_host, required
from fixtures.normal_maps import QUAD, TILT, UV_UP, encode, quad
from hypothesis import given
from hypothesis import strategies as st

import raywarp as rw
from raywarp._base.types import TEX_IDENTITY
from raywarp.core.kernels.abi.features import Features
from raywarp.core.pipeline.textures import formats
from raywarp.core.pipeline.upload.materials import normal_rows
from raywarp.scene.model import normal_map
from raywarp.scene.model.types import TextureId

# A tilt of 30 degrees towards +x and 30 towards +y (both tangent axes, so a flip of one shows).
_FINITE = st.floats(-4.0, 4.0, allow_nan=False, width=32)


def _directx(texels: np.ndarray) -> np.ndarray:
  """The same relief encoded +Y down (DirectX): green inverted."""
  out = texels.copy()
  out[..., 1] = 255 - out[..., 1]
  return out


def _render(scene: rw.Scene) -> tuple[np.ndarray, np.ndarray, bool]:
  """(mean world normal, hdr image, Features.scaled_normal_map) of `scene` seen from above."""
  r = render_host(scene, (0.0, 0.0, 1.0), fovy=10.0, res=4, kinds=frozenset({"normal", "hdr"}))
  normal = required(r.outputs.normal).numpy()[0, 0].reshape(-1, 3).mean(0)
  return normal, required(r.outputs.hdr).numpy()[0, 0, ..., :3], r.features.scaled_normal_map


def test_canonical_convention_is_y_along_dp_dv():
  """x runs along dp/du and +Y along dp/dv; a V-mirrored mapping or `X_FLIPPED` mirrors its axis."""
  mirrored_v = UV_UP * np.array([1.0, -1.0]) + np.array([0.0, 1.0])
  for scene, mirror in (
    (quad(encode(TILT)), (1.0, 1.0, 1.0)),
    (quad(encode(TILT), uvs=mirrored_v), (1.0, -1.0, 1.0)),
    (quad(encode(TILT), normal_map.X_FLIPPED), (-1.0, 1.0, 1.0)),
  ):
    normal, _, _ = _render(scene)
    np.testing.assert_allclose(normal, TILT * np.array(mirror), atol=0.01)


def test_directx_map_with_its_flip_renders_as_the_opengl_one():
  """A DirectX map read with `Y_DOWN` renders as the OpenGL one; without it the relief is
  mirrored."""
  opengl = encode(TILT)
  gl_normal, gl_hdr, gl_wide = _render(quad(opengl))
  dx_normal, dx_hdr, dx_wide = _render(quad(_directx(opengl), normal_map.Y_DOWN))
  np.testing.assert_allclose(dx_hdr, gl_hdr, rtol=1e-5, atol=1e-7)
  np.testing.assert_allclose(dx_normal, gl_normal, atol=1e-6)
  wrong_normal, wrong_hdr, _ = _render(quad(_directx(opengl)))
  np.testing.assert_allclose(wrong_normal, gl_normal * np.array([1.0, -1.0, 1.0]), atol=0.01)
  assert wrong_hdr.mean() < 0.9 * gl_hdr.mean()
  assert not gl_wide and not dx_wide  # flips keep the plain decode (and its kernels)


def test_strength_above_one_compiles_the_unclamped_decode():
  """A strength 2 whose decoded x passes 1 is not clamped."""
  tilt = np.array([math.sin(math.radians(40.0)), 0.0, math.cos(math.radians(40.0))])
  normal, _, wide = _render(quad(encode(tilt), (2.0, 2.0)))
  texel = np.round((tilt + 1.0) / 2.0 * 255.0) / 255.0 * 2.0 - 1.0
  expected = texel * np.array([2.0, 2.0, 1.0])
  assert wide
  np.testing.assert_allclose(normal, expected / np.linalg.norm(expected, keepdims=True), atol=0.01)
  _, _, half = _render(quad(encode(tilt), (0.5, 0.5)))
  assert half


def _tilt_checker(degrees: float) -> np.ndarray:
  """(64, 64, 3) uint8 checker of 1-texel normals tilted by +- `degrees` along x."""
  s, c = math.sin(math.radians(degrees)), math.cos(math.radians(degrees))
  texels = np.round((np.array([[s, 0.0, c], [-s, 0.0, c]]) + 1.0) / 2.0 * 255.0).astype(np.uint8)
  return texels[(np.arange(64)[:, None] + np.arange(64)[None, :]) % 2]


def _lit_quad(texels: np.ndarray, uv_extent: float, material: rw.Material) -> rw.Renderer[None]:
  """A 1 m quad of `material` (its texture 0: `texels`, UVs 0..uv_extent) seen straight down with a
  point light just behind the camera."""
  b = rw.SceneBuilder()
  b.add_texture(texels, colorspace="linear")
  mesh = b.add_mesh(QUAD, np.array([[0, 1, 2], [0, 2, 3]]), uvs=UV_UP * uv_extent)
  b.add_instance("mesh", mesh=mesh, material=b.add_material(material))
  light = rw.Light(
    kind=rw.scene.LightKind.SPHERE, intensity=100.0, radius=0.0, treat_as_point=True, shadow_enable=False,
    xform=np.c_[np.eye(3), [0.0, 0.0, 1.5]],
  )  # fmt: skip
  b.add_light(light)
  return render_host(b.build(), (0.0, 0.0, 1.0), fovy=1.0, res=2)


def _glossy_pixel(texels: np.ndarray, uv_extent: float, xy: tuple[float, float]) -> np.ndarray:
  """Mean radiance of `_lit_quad` in a glossy metal under normal map `texels` of strength `xy`."""
  scale, bias = normal_map.unpack(xy)
  ref = rw.scene.TextureRef(TextureId(0), scale=scale, bias=bias)
  mat = rw.Material(base_color=(0.9, 0.7, 0.3), base_metalness=1.0, specular_roughness=0.2)
  r = _lit_quad(texels, uv_extent, mat.with_texture(rw.scene.Slot.GEOMETRY_NORMAL, ref))
  assert r.features.scaled_normal_map == (xy != (1.0, 1.0)) and r.features.specular_aa
  return required(r.outputs.hdr).numpy()[0, 0, ..., :3].reshape(-1, 3).mean(0)


def test_toksvig_ignores_the_strength_of_an_unfiltered_map():
  """A uniform map at strength 0.5 shades as the same normal stored at strength 1: no added
  roughness."""
  tilt = np.array([math.sin(math.radians(30.0)), 0.0, math.cos(math.radians(30.0))])
  scaled = np.array([0.5 * tilt[0], 0.0, tilt[2]])
  np.testing.assert_allclose(
    _glossy_pixel(encode(tilt), 1.0, (0.5, 0.5)),
    _glossy_pixel(encode(scaled / math.hypot(*(float(x) for x in scaled))), 1.0, (1.0, 1.0)),
    rtol=0.06,
  )


@pytest.mark.parametrize("strength", [1.0, 2.0])
def test_toksvig_widens_the_filtered_spread(strength: float):
  """A minified 1-texel checker of +-30 degree normals averages to a short normal: the lobe
  widens."""
  wide = _glossy_pixel(_tilt_checker(30.0), 32.0, (strength, strength))
  sharp = _glossy_pixel(encode(np.array([0.0, 0.0, 1.0])), 1.0, (1.0, 1.0))  # the mean normal, unfiltered
  assert wide.mean() < 0.5 * sharp.mean()


def test_clearcoat_normal_map_toksvig_widens_coat_roughness():
  """A minified bumpy coat normal map widens the coat's lobe."""

  def coat_peak(texels: np.ndarray, uv_extent: float, *, expect_map: bool) -> float:
    ref = rw.scene.TextureRef(TextureId(0), scale=normal_map.NORMAL_UNPACK[0], bias=normal_map.NORMAL_UNPACK[1])
    mat = rw.Material(
      base_color=(0.0, 0.0, 0.0),
      specular_weight=0.0,
      coat_weight=1.0,
      coat_roughness=0.1,
      coat_ior=1.5,
      extras=rw.scene.OpenPbrExtras(textures=(("geometry_coat_normal", ref),)),
      ext=rw.scene.RaywarpExt(flags=rw.scene.MaterialFlags.COAT_GLTF),
    )
    r = _lit_quad(texels, uv_extent, mat)
    assert r.features.clearcoat and r.features.coat_normal_map == expect_map and r.features.specular_aa
    return float(required(r.outputs.hdr).numpy()[0, 0, ..., :3].mean())

  bumpy = coat_peak(_tilt_checker(45.0), 32.0, expect_map=True)
  smooth = coat_peak(encode(np.array([0.0, 0.0, 1.0])), 1.0, expect_map=False)
  assert smooth > 0.0 and bumpy < 0.5 * smooth, (bumpy, smooth)


def _features(host: rw.Scene, monkeypatch: pytest.MonkeyPatch, per_world: rw.PerWorld | None = None) -> Features:
  """The resolved Features of a CPU Renderer of `host` (no kernel compiled: Features only)."""
  monkeypatch.setattr(rw.Renderer, "_start_compiles", lambda _self: None)
  scene = rw.upload(host, "cpu")
  return rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=10.0)], resolution=(4, 4), per_world=per_world).features


def test_per_world_texel_maps_compile_the_scaled_decode(monkeypatch: pytest.MonkeyPatch):
  """Declared per-world texel maps may hold any strength: the scaled decode is compiled."""
  host = quad(encode(TILT))
  assert not _features(host, monkeypatch).scaled_normal_map
  assert _features(host, monkeypatch, rw.PerWorld(material=["tex_affine"])).scaled_normal_map


@given(st.tuples(_FINITE, _FINITE), st.tuples(_FINITE, _FINITE))
def test_scale_xy_composes(a: tuple[float, float], b: tuple[float, float]):
  ref = rw.scene.TextureRef(TextureId(0), scale=normal_map.NORMAL_UNPACK[0], bias=normal_map.NORMAL_UNPACK[1])
  twice = normal_map.scale_xy(normal_map.scale_xy(ref, a), b)
  once = normal_map.scale_xy(ref, (a[0] * b[0], a[1] * b[1]))
  np.testing.assert_allclose(twice.scale, once.scale, rtol=1e-12)
  np.testing.assert_allclose(twice.bias, once.bias, rtol=1e-12)


@given(st.tuples(_FINITE, _FINITE), st.floats(0.0, 1.0))
def test_unpack_decodes_scaled_xy(xy: tuple[float, float], t: float):
  scale, bias = normal_map.unpack(xy)
  n = np.array(scale[:3]) * t + np.array(bias[:3])
  np.testing.assert_allclose(n, [xy[0] * (2 * t - 1), xy[1] * (2 * t - 1), 2 * t - 1], atol=1e-12)


@given(st.lists(_FINITE, min_size=6, max_size=6), st.lists(st.floats(0.0, 1.0), min_size=3, max_size=3))
def test_device_texel_map_decodes_the_canonical_normal(sb: list[float], t: list[float]):
  """The device's decode of a stored texel is the binding's scale x texel + bias."""
  scale, bias = np.array([*sb[:3], 1.0], np.float32), np.array([*sb[3:], 0.0], np.float32)
  rows = normal_rows(scale, bias).astype(np.float64)
  stored = np.array([t[0], 1.0 - t[1], t[2]])
  device = 2.0 * (rows[0, :3] * stored + rows[1, :3]) - 1.0
  canonical = scale[:3].astype(np.float64) * np.array(t) + bias[:3]
  np.testing.assert_allclose(device * np.array([1.0, -1.0, 1.0]), canonical, atol=1e-5)
  np.testing.assert_array_equal(rows[:, 3], TEX_IDENTITY[:, 3])


def test_inward_normal_maps_are_rejected():
  """A map whose decoded z is never positive fails at the builder, in a slot and in an extra
  input."""
  b = rw.SceneBuilder()
  tex = b.add_texture(np.zeros((2, 2, 3), np.uint8), colorspace="linear")
  flat = rw.scene.TextureRef(tex, scale=(2.0, 2.0, 0.0, 1.0), bias=(-1.0, -1.0, 0.0, 0.0))
  with pytest.raises(ValueError, match=r"slot geometry_normal: a normal map's z"):
    b.add_material(rw.Material(textures=((rw.scene.Slot.GEOMETRY_NORMAL, flat),)))
  inward = rw.scene.TextureRef(tex, scale=(2.0, 2.0, -2.0, 1.0), bias=(-1.0, -1.0, 0.0, 0.0))
  extras = rw.scene.OpenPbrExtras(textures=(("geometry_coat_normal", inward),))
  with pytest.raises(ValueError, match=r"geometry_coat_normal: a normal map's z"):
    b.add_material(rw.Material(extras=extras))
  # Flipped z alone is fine as long as some texel points out (z = 1 - 2 t).
  b.add_material(
    rw.Material(textures=((rw.scene.Slot.GEOMETRY_NORMAL, rw.scene.TextureRef(tex, scale=(2, 2, -2, 1), bias=(-1, -1, 1, 0))),))
  )


def test_rayw_round_trip_keeps_the_per_axis_transform(tmp_path):
  b = rw.SceneBuilder()
  tex = b.add_texture(encode(TILT), colorspace="linear")
  scale, bias = normal_map.unpack((0.5, -2.0))
  ref = rw.scene.TextureRef(tex, scale=scale, bias=bias)
  mat = b.add_material(rw.Material(textures=((rw.scene.Slot.GEOMETRY_NORMAL, ref),)))
  b.add_instance("mesh", mesh=b.add_mesh(QUAD, np.array([[0, 1, 2], [0, 2, 3]]), uvs=UV_UP), material=mat)
  b.build().save(tmp_path / "n.rayw")
  loaded = rw.Scene.load(tmp_path / "n.rayw")
  np.testing.assert_array_equal(loaded.materials.tex_scale[0, rw.scene.Slot.GEOMETRY_NORMAL], scale)
  np.testing.assert_array_equal(loaded.materials.tex_bias[0, rw.scene.Slot.GEOMETRY_NORMAL], bias)


def test_normal_mip_chain_preserves_flat_and_toksvig_length():
  """The mips of a flat map stay flat; those of +-30 degree tilts keep the mean vector's length."""
  shapes = formats.level_shapes(64, 64)
  flat = formats.normal_mip_chain(np.broadcast_to(np.array([128, 128, 255], np.uint8), (64, 64, 3)).copy(), shapes)
  assert len(flat) == len(shapes)
  for level in flat:
    np.testing.assert_array_equal(level[0, 0], [128, 128, 255])
  mean = formats.normal_mip_chain(_tilt_checker(30.0), shapes)[2][0, 0].astype(np.float64) / 255.0 * 2.0 - 1.0
  assert math.sqrt(float(np.sum(mean * mean))) == pytest.approx(math.cos(math.pi / 6), abs=0.01)


def test_toksvig_anisotropic_and_grazing_geometric_aa():
  """Toksvig normal-map variance on anisotropic metals accumulates into `spec_aa_var` (no `(1 - a)`
  crushing, composes additively with geometric curvature AA), and flat surfaces stay unchanged."""
  import warp as wp

  from raywarp.core.shade.materials import evaluate, material, uv_maps

  @wp.kernel(module="unique")
  def _probe_aa(out_alpha: wp.array[wp.vec2], out_flat: wp.array[float]):
    # 1. Anisotropic metal (a=0.9, pr=0.2) with shortened mip normal |N|=0.8 + curvature.
    s = material.Surface()
    s.perceptual_roughness = 0.2
    s.anisotropy = 0.9
    s.tangent = wp.vec3(1.0, 0.0, 0.0)
    s.bitangent = wp.vec3(0.0, 1.0, 0.0)
    s = uv_maps._apply_toksvig(s, wp.vec3(0.0, 0.0, 0.8))
    var_toksvig = s.spec_aa_var
    s = evaluate._specular_aa(s, 0.3, False)
    var_combined = s.spec_aa_var
    lobes = material.Lobes()
    lobes.alpha = s.perceptual_roughness * s.perceptual_roughness
    lobes.perceptual_roughness = s.perceptual_roughness
    lobes = material._anisotropic_lobe(s, lobes)
    out_alpha[0] = wp.vec2(lobes.alpha_t, lobes.alpha_b)
    out_alpha[1] = wp.vec2(var_toksvig, var_combined)

    # 2. Flat surface (`curvature = 0`, flat normal `|N| = 1`): zero roughness change.
    sf = material.Surface()
    sf.perceptual_roughness = 0.15
    sf.anisotropy = 0.0
    sf = uv_maps._apply_toksvig(sf, wp.vec3(0.0, 0.0, 1.0))
    sf = evaluate._specular_aa(sf, 0.0, False)
    out_flat[0] = sf.perceptual_roughness

  dev = wp.get_device("cpu")
  out_alpha = wp.zeros(2, dtype=wp.vec2, device=dev)
  out_flat = wp.zeros(1, dtype=float, device=dev)
  wp.launch(_probe_aa, dim=1, inputs=[], outputs=[out_alpha, out_flat], device=dev)
  (at, ab), (v_tok, v_comb) = out_alpha.numpy().tolist()
  assert v_tok > 0.20 and v_comb > v_tok
  # Narrow axis `alpha_b` keeps full quadrature variance `sqrt(v_comb) > 0.45` (not crushed by 0.1).
  assert ab > 0.45 and at >= ab
  assert float(out_flat.numpy()[0]) == pytest.approx(0.15, abs=1e-7)
