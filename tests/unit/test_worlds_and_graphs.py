"""Many worlds, recorded graphs and memory: isolation, no stale replay, no host sync, no leak."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from collections.abc import Callable
from typing import final

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp
from conftest import NO_GI
from fixtures.poses import at, look_at, look_at_pose

import raywarp as rw
import raywarp.integrations.mujoco as rw_mj
from raywarp._base.threads import process_cores
from raywarp.core.build.variants import resolve
from raywarp.core.pipeline import graph
from raywarp.core.pipeline.derive import fields as derive_fields
from raywarp.core.pipeline.gpu_scene.binding import StaleBinding
from raywarp.core.post import decals as decals_lib
from raywarp.core.trace.optix import pixel_queues, thin_optix
from raywarp.core.trace.optix.device import params as optix_params
from raywarp.core.trace.optix.device import thin_fast_rich_programs
from raywarp.scene import Light
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.lights import LightKind
from raywarp.scene.model.material import Material
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import InstanceKind, Json


def _simple_box_scene(*, with_light: bool = True) -> rw.Scene:
  b = rw.SceneBuilder()
  mat = b.add_material(Material(base_color=(0.7, 0.3, 0.2), specular_roughness=0.5))
  b.add_instance("box", size=(1.0, 1.0, 1.0), xform=at((0.0, 0.0, -3.0)), material=mat, path="box")
  if with_light:
    b.add_light(rw.Light(kind=LightKind.DISTANT, intensity=3.0, xform=at((0.0, 0.0, 2.0))))
  b.add_camera("cam", Camera(xform=at((0.0, 0.0, 0.0))))
  return b.build()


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
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=at((0.0, 0.0, -0.05)), material=wall)
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=at((0.0, 0.0, 2.05)), material=wall)
  b.add_instance("box", size=(0.05, 2.0, 1.1), xform=at((-2.0, 0.0, 1.0)), material=wall)
  b.add_instance("box", size=(0.05, 2.0, 1.1), xform=at((2.0, 0.0, 1.0)), material=wall)
  b.add_instance("box", size=(2.0, 0.05, 1.1), xform=at((0.0, 2.0, 1.0)), material=wall)
  b.add_instance("box", size=(2.0, 0.05, 1.1), xform=at((0.0, -2.0, 1.0)), material=wall)
  b.add_instance("sphere", size=(0.45, 0.45, 0.45), xform=at((0.0, 0.4, 0.8)), material=obj_mat)
  if light_intensity > 0.0:
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=light_intensity,
        xform=at((0.0, -0.4, 1.7)),
      )
    )
  sc = b.build()
  if meta:
    sc.meta.update(meta)
  return sc


CPU = wp.get_device("cpu")


@final
class _TensorLike:
  """Minimal `torch.Tensor`-compatible buffer exposing `.data_ptr()`, `.stride()`,
  `.element_size()`, `.shape`, `.dtype`, and `.device` (no `ptr` attribute)."""

  def __init__(
    self,
    buf: np.ndarray,
    *,
    shape: tuple[int, ...] | None = None,
    strides_elems: tuple[int, ...] | None = None,
    dtype: str | None = None,
    device: str = "cpu",
  ) -> None:
    self._buf = buf
    self.shape = tuple(buf.shape) if shape is None else shape
    self._strides = tuple(s // buf.itemsize for s in buf.strides) if strides_elems is None else strides_elems
    self._elem_size = buf.itemsize
    self.dtype = f"torch.{buf.dtype}" if dtype is None else dtype
    self.device = device

  def data_ptr(self) -> int:
    return self._buf.ctypes.data

  def stride(self) -> tuple[int, ...]:
    return self._strides

  def element_size(self) -> int:
    return self._elem_size


_GRAPH_MJCF = """
<mujoco>
  <option timestep="0.01"/>
  <visual><headlight active="0"/></visual>
  <worldbody>
    <light name="key" type="point" pos="-1.0 -1.5 2.5" diffuse="2.0 2.0 2.0" castshadow="true"/>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.6 0.6 0.6 1"/>
    <body name="box" pos="0 0 0.4">
      <freejoint/>
      <geom name="box_g" type="box" size="0.25 0.25 0.25" rgba="0.8 0.3 0.2 1"/>
    </body>
    <camera name="main" pos="0 -2.6 1.2" xyaxes="1 0 0 0 0.35 0.94" fovy="55"/>
  </worldbody>
</mujoco>
"""


def _step(m: mjw.Model, d: mjw.Data) -> None:
  """`mjw.step` on the CPU: it runs on Warp's current device, wherever its arrays are."""
  with wp.ScopedDevice("cpu"):
    mjw.step(m, d)


def _mock_cpu_capture(monkeypatch: pytest.MonkeyPatch, *, replay_work: bool = False) -> None:
  """Replaces `graph.capture` with a host-only stand-in executing warmup -> before_record -> record.
  On CUDA, `Segments.launch()` replays recorded GPU work without re-entering `Renderer.render`
  (`replay_work=False`); pass `replay_work=True` to also re-execute Python work on CPU."""

  @final
  class _ReplaySegments:
    def __init__(self, work: Callable[[], None]) -> None:
      self._work = work
      self.launches = 0

    def launch(self) -> None:
      self.launches += 1
      if replay_work:
        self._work()

  def _fake_capture(
    device: wp.DeviceLike,
    work: Callable[[], None],
    *,
    before_record: Callable[[], None] | None = None,
  ) -> _ReplaySegments:
    work()
    if before_record is not None:
      before_record()
    work()
    return _ReplaySegments(work)

  monkeypatch.setattr(graph, "capture", _fake_capture)


def _simple_scene() -> rw.GpuScene:
  """Minimal 1-sphere scene with 1 light and 1 camera on CPU."""
  b = SceneBuilder()
  m0 = b.add_material(Material(base_color=(0.7, 0.3, 0.2)))
  b.add_instance(InstanceKind.SPHERE, size=(0.3, 0.3, 0.3), material=m0)
  b.add_light(Light.sun((0.2, 0.3, -0.9), illuminance=3.0))
  cam_m = np.eye(4, dtype=np.float32)[:3]
  cam_m[:, 3] = (0.0, 0.0, 2.0)
  b.add_camera("cam0", Camera(xform=cam_m, focal_length=28.0))
  return rw.upload(b.build(), device="cpu")


def _reflective_room() -> rw.Scene:
  """Reflective PBR room with glossy floor, chrome spheres, and 2 soft-shadow area lights."""
  b = rw.SceneBuilder()
  wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.72), specular_roughness=0.8))
  floor = b.add_material(rw.Material(base_color=(0.35, 0.32, 0.28), specular_roughness=0.22, base_metalness=0.2))
  chrome = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.92), specular_roughness=0.12, base_metalness=0.95))
  red = b.add_material(rw.Material(base_color=(0.8, 0.15, 0.12), specular_roughness=0.35))
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=at((0.0, 0.0, -0.05)), material=floor)
  b.add_instance("box", size=(3.0, 3.0, 0.05), xform=at((0.0, 0.0, 2.55)), material=wall)
  b.add_instance("box", size=(0.05, 3.0, 1.3), xform=at((-3.0, 0.0, 1.25)), material=wall)
  b.add_instance("box", size=(0.05, 3.0, 1.3), xform=at((3.0, 0.0, 1.25)), material=wall)
  b.add_instance("box", size=(3.0, 0.05, 1.3), xform=at((0.0, 3.0, 1.25)), material=wall)
  b.add_instance("box", size=(3.0, 0.05, 1.3), xform=at((0.0, -3.0, 1.25)), material=wall)
  b.add_instance("sphere", size=(0.45, 0.45, 0.45), xform=at((-0.6, 0.5, 0.45)), material=chrome)
  b.add_instance("sphere", size=(0.4, 0.4, 0.4), xform=at((0.65, 0.4, 0.4)), material=red)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0, radius=0.25, xform=at((-0.8, -0.5, 2.1))))
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=45.0, radius=0.25, xform=at((0.9, -0.3, 2.0))))
  return b.build()


_MJ_ROOM_XML = """
<mujoco>
  <option timestep="0.01"/>
  <visual>
    <headlight ambient="0 0 0" diffuse="0 0 0" specular="0 0 0"/>
  </visual>
  <worldbody>
    <light name="key" pos="0 -1.2 2.2" dir="0 0.4 -1.0" diffuse="2.0 2.0 2.0" castshadow="true"/>
    <geom name="floor" type="plane" size="4 4 0.1" rgba="0.7 0.7 0.7 1"/>
    <body name="box" pos="0 0.4 0.3">
      <freejoint name="j"/>
      <geom name="box_g" type="box" size="0.25 0.25 0.25" rgba="0.8 0.2 0.2 1"/>
    </body>
    <camera name="main" pos="0 -2.2 1.0" xyaxes="1 0 0 0 0.3 0.95" fovy="55"/>
  </worldbody>
</mujoco>
"""


def test_graph_arrays_static_cache_tracks_active_and_surface_ext() -> None:
  """`_graph_arrays(None)` updates when `active=` array object or `surface_ext` changes."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    with rw.Renderer(gpu, nworld=4, resolution=(8, 8)) as r:
      a1 = wp.array(np.array([0, 1], dtype=np.int32), dtype=int)
      a2 = wp.array(np.array([2, 3], dtype=np.int32), dtype=int)
      r.render(active=a1)
      d1 = r._graph_arrays(None)
      assert d1.get("render.active") is a1
      r.render(active=a2)
      d2 = r._graph_arrays(None)
      assert d2.get("render.active") is a2


def test_per_world_sensor_noise_grading_aberration_auto_enabled() -> None:
  """`PerWorld(env=...)` for `sensor.noise`, `grading.*`, and `sensor.aberration` work under
  default settings."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    # 1. sensor.noise
    with rw.Renderer(gpu, nworld=2, resolution=(16, 16), per_world=rw.PerWorld(env=["sensor.noise"])) as r:
      assert r._display.sensor is not None and r._display.sensor.params.noise is True
      r.per_world["sensor.noise"].assign(np.array([[1.0e8, 0.0], [50.0, 10.0]], dtype=np.float32))
      r.render(seed=1)
      assert r.outputs.rgb is not None
      rgb = r.outputs.rgb.numpy()
      assert not np.array_equal(rgb[0], rgb[1])

    # 2. grading.saturation
    with rw.Renderer(gpu, nworld=2, resolution=(16, 16), per_world=rw.PerWorld(env=["grading.saturation"])) as r:
      assert r._display.imaging is not None and r._tables.grading.active
      r.per_world["grading.saturation"].assign(np.array([1.0, 0.0], dtype=np.float32))
      r.render()
      assert r.outputs.rgb is not None
      rgb = r.outputs.rgb.numpy()
      # World 1 is desaturated (R == G == B), world 0 retains color.
      w1 = rgb[1, 0]
      assert np.max(np.abs(w1[:, :, 0].astype(int) - w1[:, :, 1].astype(int))) <= 2
      assert not np.array_equal(rgb[0], rgb[1])

    # 3. sensor.aberration
    with rw.Renderer(gpu, nworld=2, resolution=(16, 16), per_world=rw.PerWorld(env=["sensor.aberration"])) as r:
      assert r._display.imaging is not None and r._tables.grading.active
      r.per_world["sensor.aberration"].assign(np.array([0.0, 0.15], dtype=np.float32))
      r.render()
      assert r.outputs.rgb is not None
      rgb = r.outputs.rgb.numpy()
      assert not np.array_equal(rgb[0], rgb[1])


def test_active_subset_leaves_the_other_worlds_alone() -> None:
  """`render(active=subset)` updates the active worlds and leaves the others untouched."""
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_simple_box_scene())
    pw = rw.PerWorld(env=["sensor.noise", "grading.saturation"], light=["strength"])
    with rw.Renderer(gpu, nworld=3, resolution=(8, 8), per_world=pw) as r:
      r.render(seed=1)
      assert r.outputs.rgb is not None
      before = r.outputs.rgb.numpy().copy()
      r.per_world["grading.saturation"].assign(np.array([0.0, 0.0, 0.0], dtype=np.float32))
      r.per_world["light.strength"].assign(np.array([[20.0], [20.0], [20.0]], dtype=np.float32))
      active = wp.array(np.array([0], dtype=np.int32), dtype=int)
      r.render(seed=2, active=active)
      assert r.outputs.rgb is not None
      after = r.outputs.rgb.numpy()
      assert not np.array_equal(after[0], before[0])
      np.testing.assert_array_equal(after[1], before[1])
      np.testing.assert_array_equal(after[2], before[2])


def test_reset_worlds_and_inplace_scalar_updates_preserve_graph_version() -> None:
  """`reset_worlds()` keeps `_graph_version()` unchanged even under locked auto-exposure; pure
  GPU-buffer scalar `update_settings()` skips `_configure()` and preserves `_graph_version()`."""
  gpu = rw.upload(_simple_room_scene(light_intensity=50.0), device="cpu")
  cfg = rw.RenderSettings(
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    exposure=rw.settings.Exposure(mode="auto", adaptation="locked"),
    atmosphere=rw.settings.Atmosphere(haze=0.05),
    grading=rw.settings.Grading(lut="filmic", lut_strength=0.5),
    performance=rw.settings.Performance(traversal="software"),
  )
  with rw.Renderer(gpu, nworld=2, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=cfg) as r:
    pose = look_at_pose((0.0, -1.2, 0.9), (0.0, 0.4, 0.8))
    r.camera_pose.assign(np.broadcast_to(pose, (2, 1, 7)).copy())
    r.render()
    v0 = r._graph_version()

    # Full and masked reset_worlds must NOT invalidate captured graphs.
    r.reset_worlds()
    assert r._graph_version() == v0
    r.reset_worlds(wp.array([True, False], dtype=wp.bool, device="cpu"))
    assert r._graph_version() == v0

    # Pure GPU-buffer scalar changes preserve _graph_version().
    r.update_settings(**{"grading.lut_strength": 0.9})
    assert r._graph_version() == v0
    assert r._display.lut.strength == pytest.approx(0.9)

    r.update_settings(**{"atmosphere.haze": 0.15})
    assert r._graph_version() == v0

    # Manual exposure ev100 in-place update preserves _graph_version().
    r.update_settings(**{"exposure.mode": "manual", "exposure.ev100": 4.0})
    v1 = r._graph_version()
    r.update_settings(**{"exposure.ev100": 5.0})
    assert r._graph_version() == v1

    # lighting.fill updates Params.ambient cleanly.
    r.update_settings(**{"lighting.fill": 0.05})
    assert float(r._params.ambient[0]) == pytest.approx(0.05)


def test_vram_cleanup_on_toggle_off_and_close() -> None:
  """Decals can go and come back; `close()` drops the buffers and may be called twice."""
  gpu = rw.upload(_simple_room_scene(light_intensity=50.0), device="cpu")
  cfg = rw.RenderSettings(
    gi=NO_GI,
    environment=rw.settings.Environment(enabled=False),
    reflections=rw.settings.Reflections(enabled=False),
    grading=rw.settings.Grading(lut="warm"),
    performance=rw.settings.Performance(traversal="software"),
  )
  r = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(16, 16), settings=cfg)
  r.camera_pose.assign(look_at_pose((0.0, -1.2, 0.9), (0.0, 0.4, 0.8))[None, None])
  r.render()

  # set_decals(None) removes them and re-enabling works cleanly.
  d = decals_lib.make_decal(pos=(0.0, 0.4, 0.8), size=(0.4, 0.4, 0.4), color=(1.0, 0.0, 0.0, 1.0))
  r.set_decals([d])
  assert r._decals.active
  r.render()
  r.set_decals(None)
  assert not r._decals.active
  r.set_decals([d])
  assert r._decals.active
  r.render()

  # close() releases heavy GPU sub-objects and is idempotent.
  r.close()
  for name in ("_buffers", "_display", "_decals"):
    assert not hasattr(r, name), name
  assert not r._inputs
  with pytest.raises(RuntimeError, match="after close"):
    _ = r.outputs
  r.close()  # idempotent


def test_controls_and_reset_worlds_array_validation() -> None:
  """`set_segment_table` and `request_gi_relight` reject non-Warp arrays, and with `reset_worlds`
  non-contiguous arrays; `bind_outputs` names the offending output on mismatch."""
  gpu = rw.upload(_simple_room_scene(), device="cpu")
  cfg = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth"),
    gi=NO_GI,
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


def test_validation_catches_negative_fog_range_and_per_world_bad_material_id() -> None:
  """Validation catches negative `fog.range` and out-of-range `instance.material` (999 and -2) in
  world 1 even when `instance.pos` is static (1-row)."""
  b = rw.SceneBuilder()
  m0 = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance("box", material=m0, size=(0.5, 0.5, 0.5), xform=np.eye(4, dtype=np.float32))
  b.add_light(rw.Light.sun((0.0, 0.0, -1.0), illuminance=2.0))
  gpu = rw.upload(b.build(), device="cpu")
  cam = rw.CameraSpec(fovy=45.0)
  pose = wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity())

  # Negative fog.range in world 1 raises.
  with rw.Renderer(
    gpu,
    nworld=2,
    cameras=[cam],
    resolution=(8, 8),
    per_world=rw.PerWorld(env=["fog.range"]),
  ) as r:
    r.camera_pose.assign([[pose], [pose]])
    r.per_world["fog.range"].assign(np.array([[0.0, 10.0, 0.0], [0.0, 10.0, -0.5]], dtype=np.float32))
    with pytest.raises(ValueError, match=r"fog\.range"):
      r.render()

  # Out-of-range per-world instance.material=999 and -2 in world 1 (with 1-row static poses!).
  for bad_id in (999, -2):
    with rw.Renderer(
      gpu,
      nworld=2,
      cameras=[cam],
      resolution=(8, 8),
      per_world=rw.PerWorld(material=["instance.material"]),
    ) as r:
      r.camera_pose.assign([[pose], [pose]])
      r.per_world["instance.material"].assign(np.array([[0], [bad_id]], dtype=np.int32))
      with pytest.raises(ValueError, match=r"instance\.material"):
        r.render()

  assert derive_fields.DERIVED_SLOTS["material.coat_eta"] == "material.coat_ior"


def test_store_words_preserves_nonzero_base_offset_for_worlds_64_to_128() -> None:
  """`store_words` must preserve incoming base `p.offset` when `chunk == 0` AND add `base + i *
  chunk` across chunks so `render_inline_rich` >16.7M threads renders worlds 64..128."""
  base_offset = 64 * 512 * 512  # 16,777,216 (first pixel of world 64 at 512x512)
  rp = thin_fast_rich_programs.RichLaunchParams()
  rp.offset = wp.int64(base_offset)
  words, nword, offset_word = optix_params.store_inputs(rp)

  with wp.ScopedDevice(CPU):
    # Single-chunk (`chunk == 0`): incoming `base_offset` MUST be preserved (was clobbered to 0).
    dst1 = wp.zeros((1, nword), dtype=wp.uint32, device=CPU)
    wp.launch(
      optix_params.store_words,
      dim=(1, nword),
      inputs=[words, nword, offset_word, wp.int64(0)],
      outputs=[dst1],
      device=CPU,
    )
    out1 = dst1.numpy()[0]
    got_single = int(out1[offset_word]) | (int(out1[offset_word + 1]) << 32)
    assert got_single == base_offset, f"store_words clobbered base offset: {got_single} != {base_offset}"

    # Multi-chunk (`chunk == 4_194_304`): chunks get `base + i * chunk`, covering worlds 64..128!
    chunk = 4_194_304
    nchunks = 4
    dst4 = wp.zeros((nchunks, nword), dtype=wp.uint32, device=CPU)
    wp.launch(
      optix_params.store_words,
      dim=(nchunks, nword),
      inputs=[words, nword, offset_word, wp.int64(chunk)],
      outputs=[dst4],
      device=CPU,
    )
    out4 = dst4.numpy()
    for c in range(nchunks):
      got = int(out4[c, offset_word]) | (int(out4[c, offset_word + 1]) << 32)
      assert got == base_offset + c * chunk
      first_world = got // (512 * 512)
      last_world = (got + chunk - 1) // (512 * 512)
      assert first_world == 64 + c * 16
      assert last_world == 64 + (c + 1) * 16 - 1


@pytest.mark.parametrize("mutation", ["pointer", "shape", "strides", "dtype", "device", "removed", "added"])
def test_graph_fingerprint_supports_data_ptr_tensors(mutation: str) -> None:
  """`graph.fingerprint` and `RenderGraph(arrays=...)` accept `.data_ptr()` / `.stride()` tensors
  directly (like `torch.Tensor` in `docs/robotics.md`), allow in-place writes, and raise
  `StaleBinding` on pointer, shape, stride, dtype, device, or key changes."""

  @final
  class _StubRenderer:
    def __init__(self) -> None:
      self.device = wp.get_device("cpu")

    def _graph_version(self) -> int:
      return 0

    def _graph_arrays(self, sim: object) -> dict[str, wp.array]:
      return {}

    def _before_replay(self, sim: object) -> None:
      pass

    def _replayed(self) -> None:
      pass

  @final
  class _StubSegments:
    def __init__(self) -> None:
      self.launches = 0

    def launch(self) -> None:
      self.launches += 1

  raw = np.zeros((4, 3), dtype=np.float32)
  actions = _TensorLike(raw, device="cuda:0")
  wp_buf = wp.zeros(4, dtype=wp.float32, device="cpu")
  fp_t = graph.fingerprint(actions)
  assert fp_t[0] == actions.data_ptr()
  assert fp_t[1] == (4, 3)
  assert fp_t[2] == (12, 4)  # byte strides
  assert fp_t[3] == "torch.float32"
  assert fp_t[4] == "cuda:0"

  # Also verify `__array_interface__` (NumPy ndarray) works cleanly.
  fp_np = graph.fingerprint(raw)
  assert fp_np[0] == raw.ctypes.data
  assert fp_np[1] == (4, 3)

  holder: dict[str, object] = {"actions": actions, "wp_buf": wp_buf}
  seg = _StubSegments()
  rg = graph.RenderGraph(_StubRenderer(), seg, None, arrays=lambda: holder)  # pyrefly: ignore[bad-argument-type]

  # In-place buffer write keeps graph valid.
  raw.fill(2.5)
  rg.launch()
  assert seg.launches == 1

  if mutation == "pointer":
    holder["actions"] = _TensorLike(np.zeros((4, 3), dtype=np.float32), device="cuda:0")
  elif mutation == "shape":
    holder["actions"] = _TensorLike(raw, shape=(2, 6), strides_elems=(6, 1), device="cuda:0")
  elif mutation == "strides":
    holder["actions"] = _TensorLike(raw, shape=(4, 3), strides_elems=(1, 4), device="cuda:0")
  elif mutation == "dtype":
    holder["actions"] = _TensorLike(raw, dtype="torch.int32", device="cuda:0")
  elif mutation == "device":
    holder["actions"] = _TensorLike(raw, device="cpu")
  elif mutation == "removed":
    holder.pop("actions")
  else:
    holder["extra"] = _TensorLike(np.zeros(2, dtype=np.float32), device="cuda:0")

  with pytest.raises(StaleBinding, match="caller"):
    rg.launch()
  assert seg.launches == 1


def test_graph_fingerprint_real_torch_tensor() -> None:
  """Real `torch.Tensor` (when PyTorch is installed) fingerprints cleanly and detects swaps."""
  torch = pytest.importorskip("torch")
  t = torch.zeros((4, 3), dtype=torch.float32)
  fp = graph.fingerprint(t)
  assert fp[0] == t.data_ptr()
  assert fp[1] == (4, 3)
  assert fp[2] == (12, 4)
  assert graph.fingerprint(t.t()) != fp
  assert graph.fingerprint(t.reshape(2, 6)) != fp
  assert graph.fingerprint(t.view(torch.int32)) != fp


def test_capture_fast_locked_auto_reset_worlds_zero_sync(monkeypatch: pytest.MonkeyPatch) -> None:
  """`Renderer.capture()` + `FAST` + `exposure.adaptation="locked"` survives `reset_worlds()` and
  eager `render()` without raising `StaleBinding`, AND `graph.launch()` triggers strictly 0
  `wp.synchronize_device` calls even immediately after `reset_worlds()`."""
  _mock_cpu_capture(monkeypatch)
  mjm = mujoco.MjModel.from_xml_string(_GRAPH_MJCF)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=2)
    mjw.forward(m, d)
  scene = rw_mj.scene(mjm, m)
  cfg = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      **{
        "performance.traversal": "software",
        "gi.enabled": True,
        "gi.rays": 32,
        "gi.bake_updates": 2,
        "exposure.mode": "auto",
        "exposure.adaptation": "locked",
      }
    )
  )

  with rw.Renderer(scene, nworld=2, cameras=["main"], resolution=(24, 18), settings=cfg) as r:
    # Eager render before capture still uses the inline locked-exposure fast path.
    r.render(d)
    assert r._hold.left_out == "display"

    actions = _TensorLike(np.zeros((2, 1), dtype=np.float32))
    g = r.capture(lambda: _step(m, d), sim=d, arrays=lambda: {"actions": actions})
    assert r._hold.left_out != "display"

    # Simulate W7-2 Block 3 sequence: reset_worlds -> eager render -> reset_worlds -> launch!
    r.reset_worlds()
    r.render(d)
    r.reset_worlds()

    sync_calls: list[wp.DeviceLike] = []
    orig_sync = wp.synchronize_device

    def _spy_sync(dev: wp.DeviceLike = None) -> None:
      sync_calls.append(dev)
      orig_sync(dev)

    monkeypatch.setattr(wp, "synchronize_device", _spy_sync)
    g.launch(d)
    g.launch(d)
    assert sync_calls == [], f"RenderGraph.launch synchronized device: {sync_calls}"


@pytest.mark.parametrize("nworld", [1, 4])
def test_capture_inplace_per_world_material_light_gi_on_no_stale_binding(monkeypatch: pytest.MonkeyPatch, nworld: int) -> None:
  """In-place `PerWorld` material/light writes after `r.capture()` with `gi.enabled=True` do NOT
  raise `StaleBinding` (`Relight`) and keep 0 `wp.synchronize_device` calls during
  `graph.launch()`."""
  _mock_cpu_capture(monkeypatch, replay_work=True)
  mjm = mujoco.MjModel.from_xml_string(_GRAPH_MJCF)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=nworld)
    mjw.forward(m, d)
  scene = rw_mj.scene(mjm, m)
  pw = rw.PerWorld(material=["color"], light=["strength", "color"], camera=["fovy"])
  cfg = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      **{
        "performance.traversal": "software",
        "gi.enabled": True,
        "gi.rays": 32,
        "gi.bake_updates": 2,
        "exposure.mode": "manual",
        "exposure.ev100": 0.0,
      }
    )
  )

  with rw.Renderer(scene, nworld=nworld, cameras=["main"], resolution=(24, 18), settings=cfg, per_world=pw) as r:
    g = r.capture(lambda: _step(m, d), sim=d)
    vol = r.debug.gi_volume
    assert vol is not None
    assert vol.relight is not None

    sync_calls: list[object] = []
    orig_sync = wp.synchronize_device
    monkeypatch.setattr(wp, "synchronize_device", lambda dev=None: (sync_calls.append(dev), orig_sync(dev)))

    # In-place PerWorld material mutation + launch
    bc = r.per_world["instance.color"].numpy().copy()
    bc[..., :3] = (0.1, 0.9, 0.2)
    r.per_world["instance.color"].assign(bc)
    g.launch(d)

    # In-place PerWorld light strength + color + camera.fovy mutation + launch
    ls = r.per_world["light.strength"].numpy().copy()
    ls[:] *= 2.5
    r.per_world["light.strength"].assign(ls)
    lc = r.per_world["light.color"].numpy().copy()
    lc[:] = (0.3, 0.8, 1.0)
    r.per_world["light.color"].assign(lc)
    fv = r.per_world["camera.fovy"].numpy().copy()
    fv[:] = 45.0
    r.per_world["camera.fovy"].assign(fv)
    g.launch(d)
    g.launch(d)

    assert sync_calls == [], f"RenderGraph.launch synchronized device: {sync_calls}"
    # Genuine setting change still invalidates the captured graph cleanly.
    r.update_settings(**{"post.tone_mapper": "agx"})
    with pytest.raises(StaleBinding):
      g.launch(d)


def test_per_world_randomisation_untouched_worlds_bit_exact() -> None:
  """Randomizing world 1's material color and light strength leaves untouched worlds 0 and 2
  strictly bit-identical under both manual exposure and locked auto-exposure."""
  b = rw.SceneBuilder()
  floor_m = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  ball_m = b.add_material(rw.Material(base_color=(0.2, 0.4, 0.8), specular_roughness=0.3))
  b.add_instance("box", size=(4.0, 4.0, 0.1), xform=at((0.0, 0.0, -0.1)), material=floor_m)
  b.add_instance("sphere", size=(0.5, 0.5, 0.5), xform=at((0.0, 0.0, 0.5)), material=ball_m)
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=250.0, radius=0.1, xform=at((1.2, -1.5, 2.5))))
  sc = b.build()
  cam_pose = np.broadcast_to(
    np.array([[[0.0, -3.0, 1.2, 0.6427876, 0.0, 0.0, 0.76604444]]], dtype=np.float32), (3, 1, 7)
  ).copy()

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    for exp_mode in ("manual", "auto"):
      rs = (
        rw.RenderSettings()
        .replace(rw.BALANCED)
        .replace(
          **{
            "outputs": rw.Outputs.of("rgb", "seg"),
            "exposure.mode": exp_mode,
            **({"exposure.ev100": 4.0} if exp_mode == "manual" else {}),
            "gi.enabled": False,
            "aa.mode": "none",
          }
        )
      )
      r = rw.Renderer(
        gpu,
        nworld=3,
        cameras=[rw.CameraSpec()],
        resolution=(24, 24),
        settings=rs,
        per_world=rw.PerWorld(material=["base_color"], light=["strength"]),
      )
      try:
        r.camera_pose.assign(cam_pose)
        # In locked auto-exposure mode, frame 0 meters through deferred display and locks exposure
        # for frame 1+; lock once before capturing the steady baseline.
        if exp_mode == "auto":
          r.render()
        out0 = r.render()
        assert out0.rgb is not None and out0.seg is not None
        base_rgb = out0.rgb.numpy().copy()
        base_seg = out0.seg.numpy().copy()
        np.testing.assert_array_equal(base_rgb[1], base_rgb[0])

        # Mutate only world 1's material color & light strength.
        col = r.per_world["material.base_color"]
        cols = col.numpy()
        cols[1, ball_m, :3] = [0.95, 0.1, 0.05]
        col.assign(cols)
        li = r.per_world["light.strength"]
        strengths = li.numpy()
        strengths[1] *= 2.5
        li.assign(strengths)

        out1 = r.render()
        assert out1.rgb is not None and out1.seg is not None
        rgb1 = out1.rgb.numpy()
        seg1 = out1.seg.numpy()
        for w in (0, 2):
          np.testing.assert_array_equal(rgb1[w], base_rgb[w], err_msg=f"exp={exp_mode} world {w} rgb shifted")
          np.testing.assert_array_equal(seg1[w], base_seg[w], err_msg=f"exp={exp_mode} world {w} seg shifted")
        assert np.mean(rgb1[1] != base_rgb[1]) > 0.1, f"exp={exp_mode} world 1 did not reflect randomization"
      finally:
        r.close()


def test_queues_hold_only_what_the_frame_needs():
  """`PixelQueues` allocates 52 bytes a reflection ray (68 with coats, 4
  more for the indirect output) and, only with shadows, a point and its rays for every pixel."""
  assert thin_optix.OPTIX_REFL_CHUNK_THREADS == 8_388_608

  cap = 1024
  size = pixel_queues.QueueSize(
    rays=cap,
    pixels=cap,
    coated=False,
    layers=0,
    split=False,
    sums=True,
    shadow_rays=0,
    shadow_seen=False,
    shadow_surface=False,
    shadow_rest=False,
    shadow_head=False,
  )
  rq = pixel_queues.PixelQueues(size, CPU)
  # pix_id(8) + origin_cone(16) + ray_dir(4) + open_spr(8) + wt_cspr(8) + normals_head(8)
  rays = (rq.pix_id, rq.origin_cone, rq.ray_dir, rq.open_spr, rq.wt_cspr, rq.normals_head)
  assert sum(a.capacity for a in rays) == cap * 52
  assert rq.sum_pixel.capacity == cap * 8
  assert rq.pixel_sum.capacity == cap * 16
  assert rq.unscale.shape == rq.shadow_origin.shape == rq.shadow_ray.shape == (1,)

  size = pixel_queues.QueueSize(
    rays=cap,
    pixels=cap,
    coated=True,
    layers=0,
    split=True,
    sums=True,
    shadow_rays=9,
    shadow_seen=True,
    shadow_surface=True,
    shadow_rest=True,
    shadow_head=True,
  )
  rq = pixel_queues.PixelQueues(size, CPU)
  assert rq.unscale.capacity == cap * 4
  assert rq.coat_dir.capacity + rq.coat_open.capacity + rq.coat_weight.capacity == cap * 16
  assert (
    rq.shadow_seen is not None and rq.shadow_surface is not None and rq.shadow_rest is not None and rq.shadow_head is not None
  )
  point = (
    rq.shadow_mark,
    rq.shadow_origin,
    rq.shadow_lit,
    rq.shadow_share,
    rq.shadow_pixel,
    rq.shadow_surface,
    rq.shadow_rest,
    rq.shadow_head,
    rq.shadow_ray,
    rq.shadow_seen,
  )
  assert sum(a.capacity for a in point) == cap * pixel_queues.shadow_point_bytes(
    9, seen=True, surface=True, rest=True, head=True
  )
  assert rq.shadow_ray.capacity == cap * 9 * 8


def test_franka_in_512_worlds_fits_in_memory():
  """Memory of Franka at 512x512 in 512 worlds, with its own two lamps and with many: 8 shaded one
  by one and the next in rank."""
  world = 512 * 512
  mib = 1024 * 1024
  other_mib = 12_220.0 - 6_144.0 - 1_536.0  # outputs, TAA, scene, BVH
  for rays, rest, most_gib in ((2, False, 5.88), (9, True, 6.91)):
    point = pixel_queues.shadow_point_bytes(rays, seen=True, surface=True, rest=rest, head=False)
    chunk_pix = min(thin_optix.OPTIX_REFL_CHUNK_THREADS, thin_optix.SHADOW_BYTES // point) // world * world
    queues_mib = chunk_pix * (52 + 8 + 16 + 4) / mib  # rays + sums' pixels + sums + vis_inst
    penumbra_mib = chunk_pix * 12 / mib
    shadows_mib = chunk_pix * point / mib
    total_gib = (other_mib + queues_mib + penumbra_mib + shadows_mib) / 1024.0
    assert chunk_pix == 32 * world
    assert shadows_mib <= 1792.0
    assert total_gib <= most_gib, f"{rays} rays: {total_gib:.3f} GiB, more than {most_gib}"


def test_renderer_close_syncs_cuda_before_destroying_resources(monkeypatch: pytest.MonkeyPatch) -> None:
  """`Renderer.close()` calls `wp.synchronize_device(self.device)` BEFORE destroying CUDA graphs
  and backend buffers when `device.is_cuda` is True."""
  gpu = _simple_scene()
  cfg = rw.RenderSettings().replace(rw.BALANCED).replace({"performance.traversal": "software", "gi.enabled": False})
  r = rw.Renderer(gpu, nworld=1, cameras=["cam0"], resolution=(8, 8), settings=cfg)

  events: list[str] = []

  class _FakeCudaDevice:
    is_cuda = True

  fake_dev = _FakeCudaDevice()
  r.device = fake_dev  # pyrefly: ignore[bad-assignment]

  class _SpyGraphs:
    def clear(self) -> None:
      events.append("graphs.clear")

  r._graphs = _SpyGraphs()  # pyrefly: ignore[bad-assignment]

  orig_backend_close = r._backend.close

  def _spy_backend_close() -> None:
    events.append("backend.close")
    orig_backend_close()

  monkeypatch.setattr(r._backend, "close", _spy_backend_close)
  monkeypatch.setattr(wp, "synchronize_device", lambda dev: events.append(f"sync:{dev is fake_dev}"))

  r.close()
  assert events[:3] == ["sync:True", "graphs.clear", "backend.close"]


def test_launch_bands_debug_mode_no_segfault(tmp_path) -> None:
  """`launch_bands` serializes CPU launches when `wp.config.mode == 'debug'` so debug-mode
  bounds-checking tests never SIGSEGV inside Warp's `hooks.forward`."""
  code = r"""
import warp as wp
wp.config.mode = "debug"
wp.init()
from raywarp.core.pipeline.platform.device import launch_bands

@wp.kernel
def _fill(offset: int, out: wp.array1d[int]):
  i = wp.tid()
  out[offset + i] = offset + i

dev = wp.get_device("cpu")
n = 16384
out = wp.zeros(n, dtype=int, device=dev)
calls = []

def _band(a: int, b: int) -> None:
  calls.append((a, b))
  wp.launch(_fill, dim=b - a, inputs=[a], outputs=[out], device=dev)

launch_bands(_fill.module, device=dev, n=n, launch=_band, min_band=64, per_core=4)
assert calls == [(0, n)], f"expected single serialized band in debug mode, got {calls}"
assert int(out.numpy()[-1]) == n - 1
print("LAUNCH_BANDS_DEBUG_OK")
"""
  # A file, not `python -c`: Warp reads kernel source via `inspect` (3.12 keeps no `-c` source).
  script = tmp_path / "launch_bands_debug.py"
  script.write_text(code)
  res = subprocess.run([sys.executable, str(script)], capture_output=True, text=True, check=False)
  assert res.returncode == 0, f"stdout={res.stdout}\nstderr={res.stderr}"
  assert "LAUNCH_BANDS_DEBUG_OK" in res.stdout


@pytest.mark.parametrize("preset", ["balanced", "quality"])
def test_cpu_banded_rich_and_taa_bit_exact_vs_serial_debug(preset: str, monkeypatch: pytest.MonkeyPatch) -> None:
  """Multi-core CPU `BALANCED` (`k_prim` + `k_bounce` + `deferred_taa_display_cpu`) and `QUALITY`
  (also exercising banded `filter_soft_shadows` + bloom) match serial `wp.config.mode ==
  'debug'` execution bit-identically (`0.00e+00`)."""
  sc = rw.upload(_reflective_room(), device="cpu")
  base = rw.RenderSettings().replace(rw.BALANCED) if preset == "balanced" else rw.RenderSettings().replace(rw.QUALITY)
  cfg = base.replace(gi=NO_GI, performance=rw.settings.Performance(traversal="software"))
  pose = np.array([[[0.0, -2.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], dtype=np.float32)

  def _render_3() -> np.ndarray:
    with rw.Renderer(sc, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(96, 96), settings=cfg) as r:
      r.camera_pose.assign(pose)
      for s in (1, 2, 3):
        r.render(seed=s)
      assert r.outputs.rgb is not None
      return r.outputs.rgb.numpy().copy()

  rgb_multi = _render_3()
  monkeypatch.setattr(wp.config, "mode", "debug")
  rgb_serial = _render_3()
  assert float(np.max(np.abs(rgb_multi.astype(np.float64) - rgb_serial.astype(np.float64)))) == 0.0
  np.testing.assert_array_equal(rgb_multi, rgb_serial)


@pytest.mark.slow  # 1-core vs multi-core CPU render benchmark (minutes)
@pytest.mark.skipif(
  sys.platform != "linux" or shutil.which("taskset") is None or process_cores() < 4,
  reason="Requires Linux with taskset and >= 4 CPU cores",
)
def test_cpu_balanced_multicore_speedup_and_bit_exact_parity(tmp_path) -> None:
  """Pinned 1-core vs multi-core subprocess benchmark proves `BALANCED` CPU rendering scales >2x
  across cores with 0.00e+00 bit-exact pixel parity."""
  script = tmp_path / "bench_cpu.py"
  script.write_text(
    "\n".join(
      [
        "import sys, time, numpy as np, raywarp as rw",
        "at = lambda pos: np.c_[np.eye(3), pos]",
        "b = rw.SceneBuilder()",
        "wall = b.add_material(rw.Material(base_color=(0.7, 0.7, 0.72), specular_roughness=0.8))",
        "floor = b.add_material(rw.Material(base_color=(0.35, 0.32, 0.28), specular_roughness=0.22, base_metalness=0.2))",
        "chrome = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.92), specular_roughness=0.12, base_metalness=0.95))",
        "b.add_instance('box', size=(3.0, 3.0, 0.05), xform=at((0.0, 0.0, -0.05)), material=floor)",
        "b.add_instance('box', size=(3.0, 3.0, 0.05), xform=at((0.0, 0.0, 2.55)), material=wall)",
        "b.add_instance('box', size=(0.05, 3.0, 1.3), xform=at((-3.0, 0.0, 1.25)), material=wall)",
        "b.add_instance('box', size=(0.05, 3.0, 1.3), xform=at((3.0, 0.0, 1.25)), material=wall)",
        "b.add_instance('box', size=(3.0, 0.05, 1.3), xform=at((0.0, 3.0, 1.25)), material=wall)",
        "b.add_instance('box', size=(3.0, 0.05, 1.3), xform=at((0.0, -3.0, 1.25)), material=wall)",
        "b.add_instance('sphere', size=(0.45, 0.45, 0.45), xform=at((-0.6, 0.5, 0.45)), material=chrome)",
        "b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=60.0, radius=0.25, xform=at((-0.8, -0.5, 2.1))))",
        "sc = rw.upload(b.build(), device='cpu')",
        "cfg = rw.RenderSettings().replace(rw.BALANCED).replace(gi=rw.settings.GI(enabled=False), performance=rw.settings.Performance(traversal='software'))",
        "pose = np.array([[[0.0, -2.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], dtype=np.float32)",
        "with rw.Renderer(sc, nworld=1, cameras=[rw.CameraSpec(fovy=55.0)], resolution=(256, 256), settings=cfg) as r:",
        "  r.camera_pose.assign(pose)",
        "  r.render(seed=1)",
        "  r.render(seed=2)",
        "  t0 = time.perf_counter()",
        "  for k in range(3):",
        "    r.render(seed=10 + k)",
        "  ms = (time.perf_counter() - t0) / 3.0 * 1000.0",
        "  np.save(sys.argv[1], r.outputs.rgb.numpy())",
        "  print(f'MS={ms:.3f}')",
      ]
    )
  )
  env = dict(os.environ)
  repo_root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
  env["PYTHONPATH"] = repo_root + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
  cpus = sorted(os.sched_getaffinity(0))
  mask_1c = str(cpus[0])
  mask_mc = ",".join(str(c) for c in cpus)

  def _run(mask: str, out_npy: str) -> float:
    proc = subprocess.run(
      ["taskset", "-c", mask, sys.executable, str(script), out_npy],
      check=True,
      capture_output=True,
      text=True,
      env=env,
    )
    for line in proc.stdout.splitlines():
      if line.startswith("MS="):
        return float(line.split("=", 1)[1])
    raise AssertionError(f"missing MS= line in stdout: {proc.stdout}")

  out_1c = str(tmp_path / "rgb_1c.npy")
  out_mc = str(tmp_path / "rgb_mc.npy")
  # Warm cache first if needed; first 1c run warms any missing CPU module, then time cleanly.
  ms_1c = _run(mask_1c, out_1c)
  ms_mc = _run(mask_mc, out_mc)
  speedup = ms_1c / max(ms_mc, 1e-6)
  assert speedup > 2.0, (
    f"expected >2.0x CPU BALANCED speedup across {len(cpus)} cores, got {speedup:.2f}x ({ms_1c:.1f} vs {ms_mc:.1f} ms)"
  )
  rgb_1c = np.load(out_1c)
  rgb_mc = np.load(out_mc)
  assert float(np.max(np.abs(rgb_1c.astype(np.float64) - rgb_mc.astype(np.float64)))) == 0.0
  np.testing.assert_array_equal(rgb_1c, rgb_mc)


def test_fast_reset_worlds_does_not_thrash_graph_version_or_sync(monkeypatch: pytest.MonkeyPatch) -> None:
  """Repeated per-world `reset_worlds(mask)` on `FAST` (with default locked auto-exposure + static
  multi-world GI) must NOT thrash `graph_version` (+34 rebuilds/15 steps before) and must invoke
  0 `wp.synchronize_device` calls when no `PerWorld` GI fields are declared."""
  mjm = mujoco.MjModel.from_xml_string(_MJ_ROOM_XML)
  with wp.ScopedDevice("cpu"):
    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=4)
    mjw.forward(m, d)
  scene = rw_mj.scene(mjm, m)
  cfg = (
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      **{
        "performance.traversal": "software",
        "gi.enabled": True,
        "gi.spacing": 1.0,
        "gi.rays": 16,
        "gi.bake_updates": 2,
        "exposure.mode": "auto",
        "exposure.adaptation": "locked",
      }
    )
  )

  with rw.Renderer(scene, nworld=4, cameras=["main"], resolution=(24, 18), settings=cfg) as r:
    # Warmup: Frame 0 bakes GI & meters+locks exposure; Frame 1 runs steady locked.
    r.render(d)
    r.render(d)
    assert r._hold.left_out == "display"

    sync_calls: list[object] = []
    orig_sync = wp.synchronize_device

    def _spy_sync(dev: wp.DeviceLike = None) -> None:
      sync_calls.append(dev)
      orig_sync(dev)

    monkeypatch.setattr(wp, "synchronize_device", _spy_sync)

    # First partial per-world reset transitions once to device-side metering; subsequent 14 steps
    # keep `graph_version` strictly constant (`+0` bumps!) and call 0 `wp.synchronize_device`.
    mask = wp.zeros(4, dtype=bool, device="cpu")
    mask_np = np.zeros(4, dtype=np.bool_)
    mask_np[0] = True
    mask.assign(mask_np)
    r.reset_worlds(mask)
    r.render(d)
    ver_after_first = r.debug.graph_version()

    for step in range(1, 15):
      mask_np[:] = False
      mask_np[step % 4] = True
      mask.assign(mask_np)
      r.reset_worlds(mask)
      r.render(d)

    assert r.debug.graph_version() == ver_after_first, (
      f"reset_worlds() thrashed graph_version: {ver_after_first} -> {r.debug.graph_version()}"
    )
    assert sync_calls == [], f"static multi-world GI reset_worlds() synchronized device: {sync_calls}"


def test_resolve_auto_textures_with_declared_material_texture() -> None:
  """Declaring per-world `material.texture` under `surfaces.textures='auto'` enables textures and
  all 5 base map roles even when the uploaded scene has zero initial textures."""
  b = rw.SceneBuilder()
  b.add_camera("cam", rw.scene.Camera(xform=look_at((0.0, -3.0, 1.0), (0.0, 0.0, 0.0))))
  m = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance("sphere", material=m, size=(0.5, 0.5, 0.5), xform=at((0.0, 0.0, 0.0)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=at((0.0, 0.0, 3.0))))
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())

  s = rw.RenderSettings()
  f_plain = resolve._surfaces(s, gpu, frozenset(), alpha=False)
  assert f_plain["textures"] is False
  assert f_plain["base_color_map"] is False

  f_dyn = resolve._surfaces(s, gpu, frozenset({"material.texture"}), alpha=False)
  assert f_dyn["textures"] is True
  assert f_dyn["base_color_map"] is True
  assert f_dyn["normal_map"] is True
  assert f_dyn["orm_map"] is True
  assert f_dyn["emissive_map"] is True
  # Opaque scenes with PerWorld(material=["texture"]) must NOT force opacity_map=True.
  assert f_dyn["opacity_map"] is False

  f_dyn_alpha = resolve._surfaces(s, gpu, frozenset({"material.texture"}), alpha=True)
  assert f_dyn_alpha["opacity_map"] is True


def test_profile_counts_the_gi_and_lut_memory() -> None:
  b = rw.SceneBuilder()
  b.add_camera("cam", rw.scene.Camera(xform=look_at((0.0, -3.0, 1.0), (0.0, 0.0, 0.0))))
  m = b.add_material(rw.Material(base_color=(0.6, 0.5, 0.4)))
  b.add_instance("sphere", material=m, size=(0.6, 0.6, 0.6), xform=at((0.0, 0.0, 0.0)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=at((0.3, 1.0, 2.0))))
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())

  g = np.linspace(0.0, 1.0, 4, dtype=np.float32)
  lut = np.stack(np.meshgrid(g, g, g, indexing="ij"), axis=-1)
  s = rw.RenderSettings().replace(
    **{
      "performance.traversal": "software",
      "gi.enabled": True,
      "gi.rays": 16,
      "gi.bake_updates": 1,
    }
  )
  with rw.Renderer(gpu, nworld=1, resolution=(16, 16), settings=s) as r:
    r.set_lut(lut, strength=1.0)
    prof = r.profile(warmup=0, repeats=1)
    assert prof.memory["light grid and GI"] > 0
    assert prof.memory["textures"] > 0


def test_resolve_reads_the_declared_per_world_fields() -> None:
  """A per-world coat adds no specular weight; without reflections no traced feature stays on."""
  b = rw.SceneBuilder()
  b.add_camera("cam", rw.scene.Camera(xform=look_at((0.0, -3.0, 1.0), (0.0, 0.0, 0.0))))
  m = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.05, base_metalness=1.0))
  b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), transmission_weight=1.0, specular_ior=1.5))
  b.add_instance("sphere", material=m, size=(0.5, 0.5, 0.5), xform=at((0.0, 0.0, 0.0)))
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=2.0, xform=at((0.0, 0.0, 3.0))))
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())
    s_auto = rw.RenderSettings(performance=rw.settings.Performance(traversal="software"))

    with rw.Renderer(
      gpu, nworld=2, resolution=(8, 8), settings=s_auto, per_world=rw.PerWorld(material=["coat_weight"])
    ) as r_coat:
      assert r_coat.features.clearcoat is True
      assert r_coat.features.specular_weight is False

    s_no_refl = s_auto.replace(**{"reflections.enabled": False})
    with rw.Renderer(gpu, nworld=2, resolution=(8, 8), settings=s_no_refl) as r_no_refl:
      assert r_no_refl.features.glossy == 0
      assert r_no_refl.features.hit_light_cap == 0
      assert r_no_refl.features.reflection_shadows == 0
      assert r_no_refl.features.light_panels is False
