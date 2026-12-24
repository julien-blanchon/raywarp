"""Environment maps and lens models on the host."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp

from raywarp.core.kernels.abi.structs import lens_coefficients
from raywarp.core.pipeline.upload.build import upload
from raywarp.core.pipeline.upload.options import SceneOptions
from raywarp.core.shade.environment import envmap
from raywarp.core.trace.rays import camera
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.images import latlong
from raywarp.scene.lighting.rig import add_environment
from raywarp.scene.model.material import Material
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import Slot, TextureRef
from raywarp.settings.surfaces import TextureStorage


@pytest.mark.parametrize(
  ("shape", "dtype"),
  [((1, 1, 3), np.float32), ((0, 8, 3), np.float32), ((4, 8), np.float32), ((4, 8, 2), np.float32), ((4, 8, 3), np.uint8)],
)
def test_invalid_environment_maps_fail_at_the_boundary(shape, dtype):
  """A map that cannot be uploaded fails with the expected shape / dtype, not deep in Warp or
  NumPy (a 1 x 1 map raised "Texture height must be a positive integer", an 8-bit map was taken
  as radiance 0..255)."""
  with pytest.raises(ValueError, match="environment map: expected"):
    envmap.EnvironmentMap(np.ones(shape, dtype), lighting=True, device=wp.get_device("cpu"))


@pytest.mark.parametrize(
  ("shape", "max_size", "expected"),
  [((64, 128), 32, (32, 64)), ((64, 128), 64, (64, 128)), ((64, 128), 0, (64, 128)), ((2, 128), 16, (1, 32))],
)
def test_sky_maps_are_halved_to_the_texture_size_cap(shape, max_size, expected):
  """The cap holds the height, 0 is no cap, and a single row is halved along its width only."""
  report = LoadReport()
  halved = envmap.downsample(np.ones((*shape, 3), np.float32), max_size, report=report, where="sky")
  assert halved.shape == (*expected, 3)
  assert bool(report.approximated) == (expected != shape)


@pytest.mark.parametrize(("max_size", "width"), [(16, 32), (0, 128)])
def test_the_scene_sky_follows_the_texture_size_cap(max_size, width):
  """Skies were stored at most 2048 wide whatever `TextureStorage.max_size` said."""
  builder = SceneBuilder()
  add_environment(builder, np.ones((64, 128, 3), np.float32), intensity=1.0, rotation=0.0)
  options = SceneOptions(textures=TextureStorage(max_size=max_size))
  gpu = upload(builder.build(), "cpu", options=options)
  assert gpu.environment.maps.maps[0].radiance.width == width
  assert ("gpu.environment.size(halved to TextureStorage.max_size)" in gpu.report.approximated) == (width != 128)


@pytest.mark.parametrize("max_size", [16, 0])
def test_a_texture_above_the_size_cap_is_reported(max_size):
  """An upload halves a large texture; its report said nothing."""
  builder = SceneBuilder()
  texture = builder.add_texture(np.random.default_rng(0).integers(0, 256, (32, 32, 3), np.uint8))
  material = Material(textures=((Slot.BASE_COLOR, TextureRef(texture)),))
  builder.add_instance("plane", size=(1, 1, 0), material=builder.add_material(material))
  report = upload(builder.build(), "cpu", options=SceneOptions(textures=TextureStorage(max_size=max_size))).report
  assert report.approximated["gpu.texture.size(halved to TextureStorage.max_size)"] == int(max_size > 0)


def test_build_environments_checks_its_lists():
  """No map and mismatched lighting flags fail with a message (were max() of an empty sequence and
  zip()'s length error)."""
  with pytest.raises(ValueError, match="at least one map"):
    envmap.build_environments([], device=wp.get_device("cpu"))
  with pytest.raises(ValueError, match="2 lighting flags for 1 maps"):
    envmap.build_environments([np.ones((4, 8, 3), np.float32)], [True, False], device=wp.get_device("cpu"))


def test_sh9_of_a_narrow_map_is_its_piecewise_constant_texels():
  """A map narrower than 2:1 gives the light of the same texels repeated."""
  h, w = 256, 32
  image = np.full((h, w, 3), 0.01, np.float32)
  image[latlong.latlong_directions(h, w) @ np.array([1.0, 0.0, 0.0]) > np.cos(0.35)] = 20.0
  narrow = envmap._sh9_irradiance(image)
  wide = envmap._sh9_irradiance(np.repeat(image, 16, axis=1))
  np.testing.assert_allclose(narrow, wide, rtol=0.0, atol=1.0e-6 * float(np.abs(wide).max()))


@wp.kernel
def _undistort(k: lens_coefficients, points: wp.array[wp.vec2], out: wp.array[wp.vec2]):
  i = wp.tid()
  u, _valid = camera.undistort_valid(k, points[i][0], points[i][1])
  out[i] = u


def _undistorted(k1: float, points: list[tuple[float, float]]) -> np.ndarray:
  k = lens_coefficients(k1, *([0.0] * 11))
  p = wp.array(np.asarray(points, np.float32), dtype=wp.vec2, device="cpu")
  out = wp.empty_like(p)
  wp.launch(_undistort, dim=len(points), inputs=[k, p], outputs=[out], device="cpu")
  return out.numpy()


def test_undistort_inverts_distort_inside_the_fold():
  """Points with a preimage are undistorted to it (unchanged by the fold guard)."""
  u = _undistorted(-0.3, [(0.2, 0.1), (0.5, 0.4)])
  r2 = (u * u).sum(1, keepdims=True)
  np.testing.assert_allclose(u * (1.0 - 0.3 * r2), [(0.2, 0.1), (0.5, 0.4)], atol=1e-4)


def test_undistort_stops_at_the_lens_fold():
  """Past the fold of a strong barrel distortion the point stays (it was mirrored)."""
  np.testing.assert_allclose(_undistorted(-0.5, [(0.5, 0.4)]), [(0.5, 0.4)])
