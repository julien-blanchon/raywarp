"""3D colour-grading LUTs: the `.cube` parser, the presets, the device lookup and
`Renderer.set_lut`."""

from __future__ import annotations

import time

import numpy as np
import pytest
import warp as wp
from fixtures.conformance import module_loads

import raywarp as rw
from raywarp.core.post.grading.lut import (
  LUT_PRESETS,
  CubeLUT,
  Lut3DParams,
  load_cube_lut,
  lut_preset,
  sample_lut_3d_tetrahedral,
  save_cube_lut,
)

# Multi-color unlit scene: grey card + saturated red, green, blue, dark and bright patches.
SCENE_XML = """
<mujoco>
  <worldbody>
    <geom name="bg" type="box" pos="0 0 0" size="5 5 0.01" rgba="0.45 0.45 0.45 1"/>
    <geom name="red" type="box" pos="-0.45 0.25 0.05" size="0.22 0.22 0.02" rgba="0.85 0.15 0.12 1"/>
    <geom name="green" type="box" pos="0.0 0.25 0.05" size="0.22 0.22 0.02" rgba="0.15 0.80 0.20 1"/>
    <geom name="blue" type="box" pos="0.45 0.25 0.05" size="0.22 0.22 0.02" rgba="0.12 0.22 0.85 1"/>
    <geom name="dark" type="box" pos="-0.35 -0.28 0.05" size="0.25 0.22 0.02" rgba="0.08 0.08 0.08 1"/>
    <geom name="bright" type="box" pos="0.35 -0.28 0.05" size="0.25 0.22 0.02" rgba="0.88 0.88 0.88 1"/>
    <camera name="cam" pos="0 0 2.4" xyaxes="1 0 0 0 1 0" fovy="45"/>
  </worldbody>
</mujoco>
"""
RES = (32, 24)
UNLIT = {"surfaces.shading": "unlit", "post.tone_mapper": "clamp", "exposure.mode": "manual"}


def test_cube_roundtrip_r_fastest_and_domain(tmp_path) -> None:
  """Adobe `.cube` round-trip preserves R-fastest `[b, g, r]` ordering, `TITLE` and domain."""
  n = 5
  t = np.linspace(0.0, 1.0, n, dtype=np.float32)
  # Asymmetric cross-channel mapping so any axis transposition fails loudly.
  expected = np.empty((n, n, n, 3), dtype=np.float32)
  lines = [
    "# Adobe 3D LUT test comment",
    "",
    'TITLE "Asymmetric Test LUT"',
    f"LUT_3D_SIZE {n}",
    "DOMAIN_MIN -0.10 0.05 0.10  # inline comment",
    "DOMAIN_MAX 1.20 0.95 1.10",
    "",
  ]
  for bi, bv in enumerate(t):
    for gi, gv in enumerate(t):
      for ri, rv in enumerate(t):
        out_r = float(0.15 + 0.55 * rv + 0.20 * gv)
        out_g = float(0.05 + 0.10 * rv + 0.65 * gv + 0.15 * bv)
        out_b = float(0.25 + 0.15 * rv + 0.50 * bv)
        expected[bi, gi, ri] = np.array([out_r, out_g, out_b], dtype=np.float32)
        lines.append(f"{out_r:.6f} {out_g:.6f} {out_b:.6f}")

  p = tmp_path / "asym.cube"
  p.write_text("\n".join(lines) + "\n", encoding="utf-8")

  loaded = rw.load_cube_lut(p)
  assert isinstance(loaded, CubeLUT)
  assert loaded.title == "Asymmetric Test LUT"
  assert loaded.size == n
  assert loaded.table.shape == (n, n, n, 3)
  assert loaded.table.dtype == np.float32
  np.testing.assert_allclose(loaded.domain_min, (-0.10, 0.05, 0.10), atol=1e-6)
  np.testing.assert_allclose(loaded.domain_max, (1.20, 0.95, 1.10), atol=1e-6)
  np.testing.assert_allclose(loaded.table, expected, atol=1e-5)

  # Round-trip through save_cube_lut -> load_cube_lut.
  p2 = save_cube_lut(tmp_path / "roundtrip.cube", loaded)
  reloaded = load_cube_lut(p2)
  assert reloaded.title == loaded.title
  assert reloaded.domain_min == loaded.domain_min
  assert reloaded.domain_max == loaded.domain_max
  np.testing.assert_allclose(reloaded.table, loaded.table, atol=1e-5)


@pytest.mark.parametrize(
  ("text", "match"),
  [
    ("LUT_1D_SIZE 4\n0 0 0\n1 1 1\n", "1D"),
    ("LUT_3D_SIZE 1\n0 0 0\n", "LUT size"),
    ("LUT_3D_SIZE 2\n0 0 0\n1 1 1\n", "expected 8"),
    ("LUT_3D_SIZE 2\nDOMAIN_MIN 1 0 0\nDOMAIN_MAX 0 1 1\n" + "0 0 0\n" * 8, "domain_min"),
    ("LUT_3D_SIZE 2\n" + "0 0 0\n" * 7 + "nan 0 0\n", "non-finite"),
  ],
)
def test_malformed_cube_files_are_refused(tmp_path, text: str, match: str) -> None:
  (tmp_path / "bad.cube").write_text(text, encoding="utf-8")
  with pytest.raises(ValueError, match=match):
    load_cube_lut(tmp_path / "bad.cube")


def test_cube_paths_outside_and_missing_are_refused(tmp_path) -> None:
  for path in (tmp_path / ".." / "escape.cube", "../escape.cube"):
    with pytest.raises(ValueError, match="traversal"):
      load_cube_lut(path)
  with pytest.raises(FileNotFoundError):
    load_cube_lut(tmp_path / "does_not_exist.cube")


def test_presets_are_finite_tables_in_range() -> None:
  t0 = time.perf_counter()
  for name in LUT_PRESETS:
    arr = rw.lut_preset(name, size=33)
    assert arr.shape == (33, 33, 33, 3) and arr.dtype == np.float32
    assert np.isfinite(arr).all() and arr.min() >= 0.0 and arr.max() <= 1.0
  assert time.perf_counter() - t0 < 0.25
  with pytest.raises(ValueError, match="unknown LUT preset"):
    lut_preset("does_not_exist")
  with pytest.raises(ValueError, match="LUT size"):
    lut_preset("filmic", size=1)


@wp.kernel
def _sample_lut(table: wp.array2d[wp.vec3], params: Lut3DParams, rgb: wp.array1d[wp.vec3]) -> None:
  i = wp.tid()
  rgb[i] = sample_lut_3d_tetrahedral(table, 0, params.size, rgb[i], params.domain_min, params.inv_span)


def test_tetrahedral_interpolation_exact_on_affine_across_all_6_tetrahedra() -> None:
  """The lookup reproduces an affine transform in all 6 tetrahedra and follows the domain."""
  dev = "cuda:0" if wp.is_cuda_available() else "cpu"
  n = 5
  dmin = (0.1, -0.2, 0.0)
  dmax = (1.1, 0.8, 2.0)
  mat = np.array([[0.7, 0.2, -0.1], [-0.05, 0.8, 0.15], [0.1, -0.1, 0.9]], dtype=np.float32)
  bias = np.array([0.05, 0.12, -0.04], dtype=np.float32)

  # Build affine LUT over [dmin, dmax].
  grid_r = np.linspace(dmin[0], dmax[0], n, dtype=np.float32)
  grid_g = np.linspace(dmin[1], dmax[1], n, dtype=np.float32)
  grid_b = np.linspace(dmin[2], dmax[2], n, dtype=np.float32)
  bb, gg, rr = np.meshgrid(grid_b, grid_g, grid_r, indexing="ij")
  coords = np.stack((rr, gg, bb), axis=-1)
  lut_arr = np.einsum("...j,ij->...i", coords, mat) + bias

  # Test points hitting all 6 orderings of (dr, dg, db) inside interior cells.
  fracs = np.array(
    [
      [0.8, 0.5, 0.2],  # dr >= dg >= db
      [0.8, 0.2, 0.5],  # dr >= db > dg
      [0.5, 0.2, 0.8],  # db > dr >= dg
      [0.2, 0.5, 0.8],  # db >= dg > dr
      [0.2, 0.8, 0.5],  # dg > db >= dr
      [0.5, 0.8, 0.2],  # dg > dr > db
    ],
    dtype=np.float32,
  )
  u = (1.0 + fracs) / float(n - 1)
  pts = np.asarray(dmin, np.float32) + u * (np.asarray(dmax, np.float32) - np.asarray(dmin, np.float32))
  expected = (pts @ mat.T) + bias

  table_wp = wp.array(lut_arr.reshape(1, n * n * n, 3), dtype=wp.vec3, device=dev)
  p = Lut3DParams()
  p.size = n
  p.domain_min = wp.vec3(*dmin)
  p.inv_span = wp.vec3(*(1.0 / (hi - lo) for lo, hi in zip(dmin, dmax, strict=True)))

  rgb = wp.array(pts, dtype=wp.vec3, device=dev)
  wp.launch(_sample_lut, dim=len(pts), inputs=[table_wp, p], outputs=[rgb], device=dev)
  np.testing.assert_allclose(rgb.numpy(), expected, atol=1e-5)


def test_identity_lut_and_strength_blending(scene) -> None:
  """The identity and strength 0 change no byte; strength 0.5 is the midpoint; alpha is kept."""
  s = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **UNLIT)
  base_u8 = s.render().out.rgb.numpy().copy()

  # Identity LUT via set_lut -> exact 0 diff.
  s.r.set_lut("identity")
  id_u8 = s.render().out.rgb.numpy().copy()
  assert int(np.abs(id_u8.astype(np.int32) - base_u8.astype(np.int32)).max()) == 0

  # Strength = 0.0 on a strong preset -> exact 0 diff.
  s.r.set_lut("warm", strength=0.0)
  zero_u8 = s.render().out.rgb.numpy().copy()
  assert int(np.abs(zero_u8.astype(np.int32) - base_u8.astype(np.int32)).max()) == 0

  # Strength = 1.0 vs 0.5 -> midpoint within 1/255 rounding.
  s.r.set_lut("warm", strength=1.0)
  full_u8 = s.render().out.rgb.numpy().copy()
  assert int(np.abs(full_u8[..., :3].astype(np.int32) - base_u8[..., :3].astype(np.int32)).max()) > 10

  s.r.set_lut("warm", strength=0.5)
  half_u8 = s.render().out.rgb.numpy().copy()
  expected_mid = 0.5 * (base_u8[..., :3].astype(np.float32) + full_u8[..., :3].astype(np.float32))
  assert float(np.abs(half_u8[..., :3].astype(np.float32) - expected_mid).max()) <= 1.01
  # Alpha untouched.
  np.testing.assert_array_equal(half_u8[..., 3], base_u8[..., 3])


def test_unknown_look_is_refused_every_time_and_names_the_setting(scene) -> None:
  """A look that is no built-in and no file raises naming `grading.lut`, also when set again."""
  s = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **UNLIT)
  before = s.render().out.rgb.numpy().copy()
  for _ in range(2):
    with pytest.raises(FileNotFoundError, match=r"grading\.lut='nonsense'"):
      s.r.update_settings({"grading.lut": "nonsense"})
    assert s.r.settings.grading.lut is None
  np.testing.assert_array_equal(s.render().out.rgb.numpy(), before)


def test_builtin_presets_produce_expected_color_shifts(scene, tmp_path) -> None:
  """Each built-in look shifts the colours its way; a `.cube` file as `grading.lut` too."""
  s = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **UNLIT)
  base = s.render().rgb()[0]

  # Warm: R increases relative to B.
  s.r.set_lut("warm")
  warm = s.render().rgb()[0]
  assert (warm[..., 0] - warm[..., 2]).mean() > (base[..., 0] - base[..., 2]).mean() + 0.05

  # Cool: B increases relative to R.
  s.r.set_lut("cool")
  cool = s.render().rgb()[0]
  assert (cool[..., 2] - cool[..., 0]).mean() > (base[..., 2] - base[..., 0]).mean() + 0.05

  # Bleach bypass: strongly desaturated (smaller RGB channel spread per pixel).
  s.r.set_lut("bleach_bypass")
  bleach = s.render().rgb()[0]
  base_chroma = np.ptp(base, axis=-1).mean()
  bleach_chroma = np.ptp(bleach, axis=-1).mean()
  assert bleach_chroma < 0.6 * base_chroma, (bleach_chroma, base_chroma)

  # Filmic: distinct look with darker shadow / warmer highlight separation vs base.
  s.r.set_lut("filmic")
  filmic = s.render().rgb()[0]
  assert np.abs(filmic - base).max() > 0.02

  # Robotics night: green/blue dominate red.
  s.r.set_lut("robotics_night")
  night = s.render().rgb()[0]
  assert night[..., 1].mean() > night[..., 0].mean() + 0.10
  assert night[..., 2].mean() > night[..., 0].mean() + 0.10

  # Loading from a .cube file path via settings.grading.lut matches preset directly.
  cube_path = save_cube_lut(tmp_path / "warm.cube", lut_preset("warm", size=17), title="Warm 17")
  s_cube = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **{**UNLIT, "grading.lut": str(cube_path)})
  cube_rgb = s_cube.render().rgb()[0]
  assert (cube_rgb[..., 0] - cube_rgb[..., 2]).mean() > (base[..., 0] - base[..., 2]).mean() + 0.05


def test_live_set_lut_swaps_zero_recompile_and_inplace_buffer_reuse(scene) -> None:
  """A swap shows in the next frame, compiles nothing and reuses the table and the graph."""
  s = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **UNLIT)
  base_u8 = s.render().out.rgb.numpy().copy()
  features = s.r.features

  # First LUT render compiles the LUT kernel module once (if not already cached).
  s.r.set_lut("warm")
  warm_u8 = s.render().out.rgb.numpy().copy()
  assert s.r.features == features
  assert s.r._display.lut.table is not None
  table_ptr = s.r._display.lut.table.ptr
  version_before = s.r._graph_version()

  # Live swap warm -> cool (same (1, 33)) is in-place: same ptr, same graph version, zero loads.
  with module_loads() as loads:
    s.r.set_lut("cool")
    assert s.r._display.lut.table.ptr == table_ptr
    assert s.r._graph_version() == version_before
    cool_u8 = s.render().out.rgb.numpy().copy()

    # Disable LUT -> returns exact ungraded pixels, zero module loads.
    s.r.set_lut(None)
    off_u8 = s.render().out.rgb.numpy().copy()

    # Re-enable warm -> immediate warm output again, zero module loads.
    s.r.set_lut("warm")
    warm_again_u8 = s.render().out.rgb.numpy().copy()

  assert not loads, f"unexpected kernel compiles during live LUT swaps: {loads}"
  assert s.r.features == features
  np.testing.assert_array_equal(off_u8, base_u8)
  np.testing.assert_array_equal(warm_again_u8, warm_u8)
  assert (warm_u8[..., 0].astype(np.float32) - warm_u8[..., 2].astype(np.float32)).mean() > (
    cool_u8[..., 0].astype(np.float32) - cool_u8[..., 2].astype(np.float32)
  ).mean() + 20.0


def test_multi_world_lut_bank_dr_in_one_batched_render(scene) -> None:
  """Each world has the look `world_indices` gives it; a swap compiles nothing."""
  s = scene(SCENE_XML, nworld=2, cam_res=RES, outputs=rw.Outputs.of("rgb"), **UNLIT)
  base = s.render().rgb().copy()
  np.testing.assert_array_equal(base[0], base[1])

  bank = np.stack([lut_preset("warm", size=17), lut_preset("cool", size=17)], axis=0)
  assert bank.shape == (2, 17, 17, 17, 3)

  s.r.set_lut(bank)
  batched = s.render().rgb().copy()
  # World 0 is warm (R - B > base), world 1 is cool (B - R > base).
  w0_rb = (batched[0, ..., 0] - batched[0, ..., 2]).mean()
  w1_rb = (batched[1, ..., 0] - batched[1, ..., 2]).mean()
  base_rb = (base[0, ..., 0] - base[0, ..., 2]).mean()
  assert w0_rb > base_rb + 0.05
  assert w1_rb < base_rb - 0.05

  # Explicit world_indices=[1, 0] flips the per-world grading in one render.
  with module_loads() as loads:
    s.r.set_lut(bank, world_indices=[1, 0])
    swapped = s.render().rgb().copy()
  assert not loads, loads
  np.testing.assert_array_equal(swapped[0], batched[1])
  np.testing.assert_array_equal(swapped[1], batched[0])


@pytest.mark.parametrize(
  "rgb_spec",
  [
    rw.settings.ColorOutput(channels=3),
    rw.settings.ColorOutput(channels=3, planar=True, dtype="uint8"),
    rw.settings.ColorOutput(channels=3, planar=True, dtype="float16"),
    rw.settings.ColorOutput(alpha=True),
  ],
)
def test_lut_supports_all_color_output_layouts_and_preserves_alpha(scene, rgb_spec) -> None:
  """Every rgb layout is graded; alpha is kept."""
  s = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs(rgb=rgb_spec), **UNLIT)
  base = s.render().out.rgb.numpy().copy()

  s.r.set_lut("identity")
  ident = s.render().out.rgb.numpy().copy()
  if rgb_spec.dtype == "float16":
    np.testing.assert_allclose(ident.astype(np.float32), base.astype(np.float32), atol=2e-3)
  else:
    np.testing.assert_array_equal(ident, base)

  s.r.set_lut("warm")
  warm = s.render().out.rgb.numpy().copy()
  if rgb_spec.planar:
    # (nworld * ncam, 3, H, W)
    assert (warm[:, 0].astype(np.float32) - warm[:, 2].astype(np.float32)).mean() > (
      base[:, 0].astype(np.float32) - base[:, 2].astype(np.float32)
    ).mean() + (0.05 if rgb_spec.dtype == "float16" else 12.0)
  else:
    assert (warm[..., 0].astype(np.float32) - warm[..., 2].astype(np.float32)).mean() > (
      base[..., 0].astype(np.float32) - base[..., 2].astype(np.float32)
    ).mean() + 12.0
    if rgb_spec.alpha:
      np.testing.assert_array_equal(warm[..., 3], base[..., 3])


def test_the_deferred_display_grades_as_the_plain_one(scene) -> None:
  """With a deferred display (an aberration too small to see) the graded image is the same."""
  deferred = {"sensor.aberration": 1e-9, "grading.lut": "warm", "grading.lut_strength": 1.0}
  fused = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **{**UNLIT, **deferred}).render().out.rgb.numpy()
  plain = scene(SCENE_XML, cam_res=RES, outputs=rw.Outputs.of("rgb"), **UNLIT)
  plain.r.set_lut("warm", strength=1.0)
  graded = plain.render().out.rgb.numpy()
  assert np.abs(fused[..., :3].astype(np.int32) - graded[..., :3].astype(np.int32)).max() <= 1


def test_log_hdr_keeps_what_the_display_clips(scene) -> None:
  """`grading.lut_input_space="log_hdr"` keeps 3 stops apart that both clip to white, and needs the
  hdr image."""
  xml = """
  <mujoco>
    <worldbody>
      <light pos="0 0 3" dir="0 0 -1" directional="true" diffuse="4 4 4"/>
      <geom name="card" type="box" pos="0 0 0" size="2 2 0.01" rgba="0.9 0.9 0.9 1"/>
      <camera name="cam" pos="0 0 2.0" xyaxes="1 0 0 0 1 0" fovy="45"/>
    </worldbody>
  </mujoco>
  """
  log = {"post.tone_mapper": "clamp", "exposure.mode": "manual", "gi.enabled": False}
  log |= {"grading.lut": "identity", "grading.lut_input_space": "log_hdr"}
  dark, bright = (
    int(
      scene(xml, cam_res=(16, 12), outputs=rw.Outputs.of("rgb"), **log, **{"exposure.ev100": ev})
      .render()
      .out.rgb.numpy()[0, 0, 6, 8, 0]
    )
    for ev in (15.0, 12.0)
  )
  assert bright > dark + 30, (dark, bright)
  without = scene(SCENE_XML, cam_res=(16, 12), outputs=rw.Outputs.of("rgb"), **UNLIT)
  with pytest.raises(ValueError, match="log_hdr"):
    without.r.set_lut("identity", input_space="log_hdr")
