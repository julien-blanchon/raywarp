"""Targeted unit and render tests for presets (`FAST`/`BALANCED`/`QUALITY`), `SurfaceExt`
auto-wiring, `Grading(lut=...)` decoupling, CUDA-graph / `reset_worlds` / `_graph_arrays` /
scalar update fast paths, VRAM cleanup, and controls validation."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.records import record_field
from raywarp._base.types import LayerFlag
from raywarp.core.pipeline import graph as graph_lib
from raywarp.core.post import decals as decals_lib
from raywarp.scene.model.types import Json


def _look_at(pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  """Camera pose `(x, y, z, qx, qy, qz, qw)` looking from `pos` toward `target` (z-up)."""
  p = np.asarray(pos, np.float64)
  t = np.asarray(target, np.float64)
  fwd = t - p
  fwd = fwd / math.sqrt(float(fwd[0] * fwd[0] + fwd[1] * fwd[1] + fwd[2] * fwd[2]))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0]))
  r_norm = math.sqrt(float(right[0] * right[0] + right[1] * right[1] + right[2] * right[2]))
  right = np.array([1.0, 0.0, 0.0]) if r_norm < 1e-6 else right / r_norm
  up = np.cross(right, fwd)
  rot = np.column_stack([right, up, -fwd]).astype(np.float32)
  q = wp.quat_from_matrix(wp.mat33(*rot.ravel().tolist()))
  return np.array([p[0], p[1], p[2], q[0], q[1], q[2], q[3]], dtype=np.float32)


def _simple_room_scene(
  *,
  material: rw.Material | None = None,
  light_intensity: float = 40.0,
  meta: dict[str, Json] | None = None,
) -> rw.Scene:
  """Closed box room with a floor, walls, ceiling, central sphere, and one point/sphere light."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.85))
  obj_mat = b.add_material(material or rw.Material(base_color=(0.6, 0.4, 0.3), specular_roughness=0.5))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=wall)
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 2.05]], material=wall)
  b.add_instance("box", size=(0.05, 2.0, 1.1), xform=np.c_[np.eye(3), [-2.0, 0.0, 1.0]], material=wall)
  b.add_instance("box", size=(0.05, 2.0, 1.1), xform=np.c_[np.eye(3), [2.0, 0.0, 1.0]], material=wall)
  b.add_instance("box", size=(2.0, 0.05, 1.1), xform=np.c_[np.eye(3), [0.0, 2.0, 1.0]], material=wall)
  b.add_instance("box", size=(2.0, 0.05, 1.1), xform=np.c_[np.eye(3), [0.0, -2.0, 1.0]], material=wall)
  b.add_instance("sphere", size=(0.45, 0.45, 0.45), xform=np.c_[np.eye(3), [0.0, 0.4, 0.8]], material=obj_mat)
  if light_intensity > 0.0:
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=light_intensity,
        xform=np.c_[np.eye(3), [0.0, -0.4, 1.7]],
      )
    )
  sc = b.build()
  if meta:
    sc.meta.update(meta)
  return sc


# -------------------------------------------------------------------------------------------------
# 2. SurfaceExt auto-wiring from Material
# -------------------------------------------------------------------------------------------------


def test_surface_ext_auto_wiring_default_vs_material_properties() -> None:
  """Default materials leave `GpuScene.surface_ext` and `RendererTables.surface_ext` as `None`;
  scalar `specular_color` and `medium_priority` populate them cleanly."""
  # Default materials -> zero overhead (None).
  default_gpu = rw.upload(_simple_room_scene(), device="cpu")
  assert default_gpu.surface_ext is None
  with rw.Renderer(
    default_gpu,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(16, 16),
    settings=rw.RenderSettings(gi=rw.settings.GI(enabled=False), performance=rw.settings.Performance(traversal="software")),
  ) as r_def:
    assert r_def._tables.surface_ext is None  # noqa: SLF001

  # Scalar F82 copper specular_color + a default leaf + nested dielectric medium_priority.
  b = rw.SceneBuilder()
  copper = b.add_material(
    rw.Material(
      name="copper",
      base_color=(0.95, 0.64, 0.54),
      base_metalness=1.0,
      specular_color=(0.2, 0.9, 0.95),
      specular_roughness=0.25,
    )
  )
  leaf = b.add_material(
    rw.Material(
      name="leaf",
      base_color=(0.2, 0.6, 0.15),
    )
  )
  glass = b.add_material(rw.Material(name="glass", base_color=(0.95, 0.98, 1.0), transmission_weight=1.0, specular_ior=1.5))
  b.add_instance("sphere", size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3), [0.0, 0.0, 0.5]], material=copper)
  b.add_instance("box", size=(0.5, 0.02, 0.5), xform=np.c_[np.eye(3), [1.0, 0.0, 0.5]], material=leaf)
  b.add_instance("sphere", size=(0.3, 0.3, 0.3), xform=np.c_[np.eye(3), [-1.0, 0.0, 0.5]], material=glass)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0, xform=np.c_[np.eye(3), [0.0, -2.0, 2.0]]))
  sc = b.build()
  sc.meta["surface_ext"] = {"glass": {"medium_priority": 3}}

  gpu = rw.upload(sc, device="cpu")
  assert gpu.surface_ext is not None
  assert gpu.surface_ext.shape == (1, 3)
  ext_np = gpu.surface_ext.numpy()[0]
  flags = record_field(ext_np, "flags")
  spec_col = record_field(ext_np, "specular_color")
  prio = record_field(ext_np, "medium_priority")

  # Copper row: SPECULAR_COLOR bit + exact specular_color.
  assert int(flags[copper]) & int(LayerFlag.SPECULAR_COLOR)
  np.testing.assert_allclose(spec_col[copper], [0.2, 0.9, 0.95], atol=1e-6)

  # Leaf row: neutral.
  assert int(flags[leaf]) == 0
  np.testing.assert_allclose(spec_col[leaf], [1.0, 1.0, 1.0], atol=1e-6)

  # Glass row: medium_priority=3.
  assert int(prio[glass]) == 3

  # Renderer wires gpu.surface_ext into _tables.surface_ext and renders cleanly.
  with rw.Renderer(
    gpu,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=50.0)],
    resolution=(16, 16),
    settings=rw.RenderSettings(
      gi=rw.settings.GI(enabled=False),
      environment=rw.settings.Environment(enabled=False),
      performance=rw.settings.Performance(traversal="software"),
    ),
  ) as r:
    assert r._tables.surface_ext is gpu.surface_ext  # noqa: SLF001
    r.camera_pose.assign(_look_at((0.0, -2.2, 0.8), (0.0, 0.0, 0.5))[None, None])
    out = r.render()
    assert out.rgb is not None
    assert np.isfinite(out.rgb.numpy()).all()
    assert float(out.rgb.numpy()[..., :3].mean()) > 0.0


# -------------------------------------------------------------------------------------------------
# 3. Grading(lut="filmic") without a grading value & lazy Lut3DPass allocation
# -------------------------------------------------------------------------------------------------


def test_grading_lut_applies_alone_and_lazy_alloc() -> None:
  """`Grading(lut='filmic')` applies without another grading value; `lut=None` allocates no
  `Lut3DPass`."""
  gpu = rw.upload(_simple_room_scene(light_intensity=60.0), device="cpu")
  base_cfg = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    environment=rw.settings.Environment(enabled=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=2.0),
    performance=rw.settings.Performance(traversal="software"),
  )
  pose = _look_at((0.0, -1.2, 0.9), (0.0, 0.4, 0.8))[None, None]
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=base_cfg) as r_base:
    assert not r_base._display.lut.enabled  # noqa: SLF001  # lazy allocation when lut is None
    r_base.camera_pose.assign(pose)
    rgb_base = r_base.render().rgb
    assert rgb_base is not None
    img_base = rgb_base.numpy().copy()

  lut_cfg = base_cfg.replace(grading=rw.settings.Grading(lut="filmic", lut_strength=1.0))
  assert not lut_cfg.grading.on
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=lut_cfg) as r_lut:
    assert r_lut._display.lut.enabled  # noqa: SLF001
    r_lut.camera_pose.assign(pose)
    rgb_lut = r_lut.render().rgb
    assert rgb_lut is not None
    img_lut = rgb_lut.numpy().copy()

  assert int(np.abs(img_lut[..., :3].astype(np.int32) - img_base[..., :3].astype(np.int32)).max()) > 3


# -------------------------------------------------------------------------------------------------
# 4. reset_worlds graph preservation, in-place scalar update_settings, and _graph_arrays reuse
# -------------------------------------------------------------------------------------------------


def test_reset_worlds_and_inplace_scalar_updates_preserve_graph_version() -> None:
  """`reset_worlds()` keeps `_graph_version()` unchanged even under locked auto-exposure; pure
  GPU-buffer scalar `update_settings()` skips `_configure()` and preserves `_graph_version()`."""
  gpu = rw.upload(_simple_room_scene(light_intensity=50.0), device="cpu")
  cfg = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    environment=rw.settings.Environment(enabled=False),
    exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
    atmosphere=rw.settings.Atmosphere(haze=0.05),
    grading=rw.settings.Grading(lut="filmic", lut_strength=0.5),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=cfg) as r:
    pose = _look_at((0.0, -1.2, 0.9), (0.0, 0.4, 0.8))
    r.camera_pose.assign(np.broadcast_to(pose, (2, 1, 7)).copy())
    r.render()
    v0 = r._graph_version()  # noqa: SLF001

    # Full and masked reset_worlds must NOT invalidate captured graphs.
    r.reset_worlds()
    assert r._graph_version() == v0  # noqa: SLF001
    r.reset_worlds(wp.array([True, False], dtype=wp.bool, device="cpu"))
    assert r._graph_version() == v0  # noqa: SLF001

    # Pure GPU-buffer scalar changes preserve _graph_version().
    r.update_settings(**{"grading.lut_strength": 0.9})
    assert r._graph_version() == v0  # noqa: SLF001
    assert r._display.lut.strength == pytest.approx(0.9)  # noqa: SLF001

    r.update_settings(**{"atmosphere.haze": 0.15})
    assert r._graph_version() == v0  # noqa: SLF001

    # Manual exposure ev100 in-place update preserves _graph_version().
    r.update_settings(**{"exposure.mode": "manual", "exposure.ev100": 4.0})
    v1 = r._graph_version()  # noqa: SLF001
    r.update_settings(**{"exposure.ev100": 5.0})
    assert r._graph_version() == v1  # noqa: SLF001

    # lighting.fill updates Params.ambient cleanly.
    r.update_settings(**{"lighting.fill": 0.05})
    assert float(r._params.ambient[0]) == pytest.approx(0.05)  # noqa: SLF001


def test_graph_arrays_reuses_sim_dict_and_tracks_textures(monkeypatch: pytest.MonkeyPatch) -> None:
  """`_graph_arrays(sim)` returns the exact same dict object on steady-state simulator frames (so
  `FrameGraphs._fast` hits), detects swapped sim/texture arrays, and tracks `texture_version`."""
  gpu = rw.upload(_simple_room_scene(), device="cpu")
  sim_arr = wp.zeros(4, dtype=wp.float32, device="cpu")

  class _Sim:
    def __init__(self, arr: wp.array) -> None:
      self.state = arr

  monkeypatch.setattr(gpu.binding, "sources", lambda s: {"sim.state": s.state} if s is not None else {})
  with rw.Renderer(
    gpu,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(16, 16),
    settings=rw.RenderSettings(gi=rw.settings.GI(enabled=False), performance=rw.settings.Performance(traversal="software")),
  ) as r:
    sim = _Sim(sim_arr)
    a1 = r._graph_arrays(sim)  # type: ignore[arg-type]  # noqa: SLF001
    a2 = r._graph_arrays(sim)  # type: ignore[arg-type]  # noqa: SLF001
    assert a1 is a2
    assert "scene.texture_array" in a1 and "scene.tex_size" in a1 and "scene.tex_layout" in a1

    # Swapping an array on the same sim object MUST return a new dict (no stale fast-path hit).
    sim.state = wp.zeros(4, dtype=wp.float32, device="cpu")
    a3 = r._graph_arrays(sim)  # type: ignore[arg-type]  # noqa: SLF001
    assert a3 is not a1
    assert a3["sim.state"] is sim.state


# -------------------------------------------------------------------------------------------------
# 6. VRAM cleanup on toggle-off & close()
# -------------------------------------------------------------------------------------------------


def test_vram_cleanup_on_toggle_off_and_close() -> None:
  """`set_decals(None)` frees `_decal_passes` (and re-enabling works), `FrameGraphs.clear()`
  clears `_inputs._held`, and `Renderer.close()` drops heavy GPU sub-objects."""
  gpu = rw.upload(_simple_room_scene(light_intensity=50.0), device="cpu")
  cfg = rw.RenderSettings(
    gi=rw.settings.GI(enabled=False),
    environment=rw.settings.Environment(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    grading=rw.settings.Grading(lut="warm"),
    performance=rw.settings.Performance(traversal="software"),
  )
  r = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=cfg)
  r.camera_pose.assign(_look_at((0.0, -1.2, 0.9), (0.0, 0.4, 0.8))[None, None])
  r.render()

  # set_decals(None) removes them and re-enabling works cleanly.
  d = decals_lib.make_decal(pos=(0.0, 0.4, 0.8), size=(0.4, 0.4, 0.4), color=(1.0, 0.0, 0.0, 1.0))
  r.set_decals([d])
  assert r._decals.active  # noqa: SLF001
  r.render()
  r.set_decals(None)
  assert not r._decals.active  # noqa: SLF001
  r.set_decals([d])
  assert r._decals.active  # noqa: SLF001
  r.render()

  # FrameGraphs.clear() drops held array references in _inputs._held.
  fg: graph_lib.FrameGraphs[None] = graph_lib.FrameGraphs()
  fg._inputs.update({"a": wp.zeros(4, dtype=wp.float32, device="cpu")})  # noqa: SLF001
  assert len(fg._inputs._held) == 1  # noqa: SLF001
  fg.clear()
  assert len(fg._inputs._held) == 0  # noqa: SLF001

  # close() releases heavy GPU sub-objects and is idempotent.
  r.close()
  for name in ("_buffers", "_display", "_decals"):
    assert not hasattr(r, name), name
  assert not r._inputs  # noqa: SLF001
  with pytest.raises(RuntimeError, match="after close"):
    _ = r.outputs
  r.close()  # idempotent


# -------------------------------------------------------------------------------------------------
# 7. Controls & reset_worlds array validation + bind_outputs error clarity
# -------------------------------------------------------------------------------------------------


def test_controls_and_reset_worlds_array_validation() -> None:
  """`set_segment_table` and `request_gi_relight` reject non-Warp arrays, and with `reset_worlds`
  non-contiguous arrays; `bind_outputs` names the offending output on mismatch."""
  gpu = rw.upload(_simple_room_scene(), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth"),
    gi=rw.settings.GI(enabled=False),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=cfg) as r:
    # Non-Warp arrays raise TypeError.
    with pytest.raises(TypeError, match="Warp array"):
      r.set_segment_table(np.zeros((2, gpu.ninstance), dtype=np.int32))  # type: ignore[arg-type]
    with pytest.raises(TypeError, match="warp array"):
      r.request_gi_relight(np.array([True, False]))  # type: ignore[arg-type]

    # Non-contiguous Warp arrays raise ValueError.
    seg_big = wp.zeros((4, gpu.ninstance), dtype=wp.int32, device="cpu")
    seg_strided = seg_big[::2]
    assert not seg_strided.is_contiguous
    with pytest.raises(ValueError, match="contiguous"):
      r.set_segment_table(seg_strided)

    mask_big = wp.zeros(4, dtype=wp.bool, device="cpu")
    mask_strided = mask_big[::2]
    assert not mask_strided.is_contiguous
    with pytest.raises(ValueError, match="contiguous"):
      r.reset_worlds(mask_strided)
    with pytest.raises(ValueError, match="contiguous"):
      r.request_gi_relight(mask_strided)

    # bind_outputs mismatch error names the offending output buffer.
    with pytest.raises(ValueError, match=r"bind_outputs\('depth'\)"):
      r.bind_outputs(depth=wp.zeros((1, 8, 8), dtype=wp.float32, device="cpu"))
