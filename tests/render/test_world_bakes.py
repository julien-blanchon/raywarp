"""Independent worlds must never inherit another world's baked geometry or light culling."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline.baked import _bake_dynamic
from raywarp.core.shade.lights import flood
from raywarp.core.shade.lights import grid as light_grid


def _room() -> rw.Scene:
  """Static floor/wall, a movable red block and shared illumination."""
  b = rw.SceneBuilder()
  gray = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), specular_roughness=1.0))
  red = b.add_material(rw.Material(base_color=(0.9, 0.02, 0.02), specular_roughness=1.0))
  b.add_instance("box", material=gray, size=(1.0, 1.0, 0.05), path="floor")
  b.add_instance("box", material=gray, size=(1.0, 0.05, 0.7), xform=np.c_[np.eye(3), [0.0, 1.0, 0.7]], path="wall")
  b.add_instance("box", material=red, size=(0.3, 0.3, 0.3), xform=np.c_[np.eye(3), [0.0, 0.0, 0.35]], path="moving")
  b.add_environment(rw.scene.EnvironmentLight(intensity=20.0))
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=100.0, radius=0.05, xform=np.c_[np.eye(3), [0.0, 0.0, 1.8]]))
  return b.build()


def _renderer() -> rw.Renderer[None]:
  settings = rw.RenderSettings().replace(
    **{
      "outputs": rw.Outputs.of("hdr"),
      "performance.traversal": "software",
      "gi.enabled": True,
      "gi.spacing": 0.5,
      "gi.max_probes": 32,
      "gi.rays": 16,
      "gi.bake_updates": 2,
      "gi.update_every": 1,
      "reflections.enabled": False,
      "lighting.light_grid": False,
    }
  )
  r = rw.Renderer(
    rw.upload(_room(), device="cpu"),
    nworld=2,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(8, 8),
    settings=settings,
    per_world=rw.PerWorld(pose=["moving"]),
  )
  r.camera_pose.assign(np.tile(np.array([0, 0, 2, 0, 0, 0, 1], np.float32), (2, 1, 1)))
  return r


def test_static_bakes_ignore_other_world_pose() -> None:
  """The bake of world 1 does not depend on where world 0's block is."""
  images: list[np.ndarray[[int, int, int, 3], np.dtype[np.float32]]] = []
  origins: list[tuple[float, ...]] = []
  for x in (0.0, 20.0):
    with _renderer() as r:
      r.per_world.columns("instance.pos", "moving").assign(np.array([[[x, 0, 0.35]], [[0.6, 0, 0.35]]], np.float32))
      r.render()
      ctx = r.context()
      assert ctx.gi is not None
      origins.append(tuple(ctx.gi.struct.origin))
      # Also compare a periodic update after moving world 0 again.
      r.per_world.columns("instance.pos", "moving").assign(np.array([[[x + 2, 0, 0.35]], [[0.6, 0, 0.35]]], np.float32))
      out = r.render().hdr
      assert out is not None
      images.append(out.numpy()[1].copy())
  assert origins[0] == origins[1]
  np.testing.assert_array_equal(images[0], images[1])


def test_only_cut_out_inputs_take_shared_occluders_out_of_the_bake() -> None:
  """Per-world cut-outs (cutoff, texture projection, declared or live) differ per world; colors do
  not change what the bake sees."""
  with _renderer() as r:
    ctx, frame = r.context(), r.debug.frame()

    def dynamic(*fields: str) -> np.ndarray:
      return _bake_dynamic(dataclasses.replace(ctx, per_world_fields=ctx.per_world_fields | set(fields)), frame)

    for fields in ((), ("material.base_color",), ("instance.color",)):
      assert not dynamic(*fields).all(), fields
    for field in ("material.alpha_cutoff", "material.tex_uniform"):
      assert dynamic(field).all(), field
    varying = wp.zeros((2, frame.material_tex_uniform.shape[1]), dtype=bool, device="cpu")
    assert _bake_dynamic(ctx, dataclasses.replace(frame, material_tex_uniform=varying)).all()


def test_plane_only_grid_uses_light_bounds() -> None:
  """A scene of planes only takes the grid's bounds from its lights."""
  boxes = flood.Boxes(
    active=np.ones(1, bool),
    directional=np.zeros(1, bool),
    centre=np.array([[8.0, 0.0, 1.0]], np.float64),
    extent=np.zeros(1, np.float64),
  )
  # Baked._build_grid converts all plane bounds (including radius=0) to infinity.
  lo, hi = light_grid._bounds(np.zeros((1, 3), np.float32), np.full(1, np.inf, np.float32), boxes, 1.0)
  assert lo[0] < 8.0 < hi[0]
  assert np.all(hi > lo)


@pytest.mark.parametrize("source", ["declared", "live_initial", "live_later"])
def test_renderer_keeps_gi_per_world(source: str) -> None:
  """Declared, live and later-bound per-world lights each keep the GI of their world."""
  gpu = rw.upload(_room(), device="cpu")
  positions = wp.array([[(0.0, 0.0, 1.8)], [(1.0, 0.0, 1.8)]], dtype=wp.vec3, device="cpu")
  if source == "live_initial":
    gpu.tables["light.pos"] = positions
  settings = rw.RenderSettings().replace(
    **{
      "outputs": rw.Outputs.of("hdr"),
      "performance.traversal": "software",
      "gi.enabled": True,
      "lighting.light_grid": False,
      "reflections.enabled": False,
    }
  )
  per_world = rw.PerWorld(light=["strength"]) if source == "declared" else None
  with rw.Renderer(
    gpu, nworld=2, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(4, 4), settings=settings, per_world=per_world
  ) as r:
    assert r.features.gi
    r.render()
    if source == "live_later":
      vol = r.debug.gi_volume
      assert vol is not None and not vol.groups.tracked
      gpu.tables["light.pos"] = positions
      r.render()
    r.update_gi()
    vol = r.debug.gi_volume
    assert vol is not None and vol.ngroup == 1
    # Declared but equal rows: one tracked group; two distinct live rows: relit.
    assert vol.groups.tracked if source == "declared" else vol.relight is not None
    assert "gpu.gi.per_world_inputs" not in gpu.report.dropped


def test_live_light_motion_matches_unculled_render() -> None:
  """A light moved in the live table shades as without a light grid, in the same frame."""
  gpu = rw.upload(_room(), device="cpu")
  positions = wp.array([[(0.0, 0.0, 1.8)], [(0.0, 0.0, 1.8)]], dtype=wp.vec3, device="cpu")
  gpu.tables["light.pos"] = positions
  settings = rw.RenderSettings().replace(
    **{
      "outputs": rw.Outputs.of("hdr"),
      "performance.traversal": "software",
      "gi.enabled": False,
      "lighting.light_grid": True,
      "lighting.light_grid_cell": 0.5,
      "shadows.max_casters": None,
      "reflections.enabled": False,
    }
  )
  with rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=settings) as r:
    r.camera_pose.assign(np.tile(np.array([0, 0, 2, 0, 0, 0, 1], np.float32), (2, 1, 1)))
    initial = r.render().hdr
    assert initial is not None
    grid = r.context().light_grid
    assert r.features.culling and grid is not None  # Explicit True enables even a one-light grid.
    np.testing.assert_array_equal(grid.valid.numpy()[:2], [1, 1])
    world1 = initial.numpy()[1].copy()
    positions.assign(np.array([[(20.0, 0.0, 1.8)], [(0.0, 0.0, 1.8)]], np.float32))
    moved = r.render().hdr
    assert moved is not None
    np.testing.assert_array_equal(grid.valid.numpy()[:2], [0, 1])
    np.testing.assert_array_equal(moved.numpy()[1], world1)
    positions.assign(np.array([[(20.0, 0.0, 1.8)], [(0.7, -0.3, 1.2)]], np.float32))
    moved = r.render().hdr
    assert moved is not None
    with_grid = moved.numpy().copy()
    r.update_settings(**{"lighting.light_grid": False})
    exact = r.render().hdr
    assert exact is not None
    np.testing.assert_allclose(with_grid, exact.numpy(), rtol=1e-6, atol=1e-6)
