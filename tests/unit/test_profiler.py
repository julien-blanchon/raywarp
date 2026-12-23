"""`Renderer.profile`: the stage times and the memory by owner."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline import profiler


def _profile_scene() -> rw.Scene:
  """Small CPU scene with a textured box, a mesh quad, a point light, and a camera."""
  b = rw.SceneBuilder()
  img = np.full((16, 16, 4), 180, dtype=np.uint8)
  tex = b.add_texture(img, colorspace="srgb")
  mat = b.add_material(
    rw.Material(base_color=(0.8, 0.4, 0.2), textures=((rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(tex)),))
  )
  verts = np.array([[-2.0, -2.0, 0.0], [2.0, -2.0, 0.0], [2.0, 2.0, 0.0], [-2.0, 2.0, 0.0]], dtype=np.float32)
  faces = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  mesh = b.add_mesh(verts, faces)
  b.add_instance("mesh", material=mat, mesh=mesh, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_instance("box", material=mat, size=(0.4, 0.4, 0.4), xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]])
  b.add_light(
    rw.Light(
      kind=rw.scene.LightKind.SPHERE,
      treat_as_point=True,
      intensity=10.0,
      xform=np.c_[np.eye(3), [1.5, -1.5, 3.0]],
    )
  )
  b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 3.5]]))
  return b.build()


@pytest.fixture(scope="module")
def gpu_scene() -> rw.GpuScene[None]:
  with wp.ScopedDevice("cpu"):
    return rw.upload(_profile_scene())


def test_profile_times_every_stage_and_counts_memory(gpu_scene: rw.GpuScene[None], tmp_path: Path) -> None:
  settings = rw.RenderSettings().replace(rw.FAST).replace({"performance.traversal": "software"})
  with rw.Renderer(gpu_scene, nworld=2, resolution=(16, 16), settings=settings) as r:
    profile = r.profile(warmup=1, repeats=2)
    assert list(profile.stages) == ["prepare", "scene", "cameras", "accel", "bakes", "trace", "display", "sensor", "checks"]
    assert all(t.host > 0.0 and t.device == t.host for t in profile.stages.values())  # the CPU runs in the call
    assert profile.frame_ms == pytest.approx(sum(t.device for t in profile.stages.values()))
    assert profile.memory["outputs"] >= 2 * 16 * 16 * 4
    assert profile.memory["textures"] > 0 and profile.memory["geometry"] > 0
    assert r._stage is profiler.no_stage  # later frames are not timed
    profile.write_json(tmp_path / "profile.json")
    assert json.loads((tmp_path / "profile.json").read_text())["stages"].keys() == profile.stages.keys()
    for name in (*profile.stages, *profile.memory):
      assert name in str(profile)
    with pytest.raises(ValueError, match="repeats"):
      r.profile(repeats=0)
  with pytest.raises(RuntimeError, match="after close"):
    r.profile()


def test_overlapping_arrays_count_once() -> None:
  assert profiler._covered([(0, 100), (10, 20), (50, 150), (200, 210)]) == 160


def test_texture_bytes_count_the_mip_levels() -> None:
  texture = wp.Texture2D(np.zeros((8, 8, 4), np.uint8), num_mip_levels=2, device="cpu")
  assert profiler.texture_bytes(texture) == 8 * 8 * 4 + 4 * 4 * 4
