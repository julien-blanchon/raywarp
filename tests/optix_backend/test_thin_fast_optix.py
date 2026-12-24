"""The inline OptiX paths, `fast` and `rich`: launch-parameter sizes, bound entries and register
caps, which path a frame takes (`inline_fast_tier`), the PTX of the programs, and, on a fake OptiX,
which programs each kind of frame compiles, launches and replays from a captured graph."""

from __future__ import annotations

import ctypes
import math
import re
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from fixtures import optix_fake

import raywarp as rw
from raywarp._base.warp_structs import struct_mirror
from raywarp.core.kernels.abi.output_layout import OutputLayout
from raywarp.core.kernels.wf_common import CAM_DISTORTION, CAM_PINHOLE, THIN_REFLECT, THIN_SINGLE_CAM
from raywarp.core.trace.optix import accel, api, modules, ptx, thin_optix
from raywarp.core.trace.optix.context import OptixObject
from raywarp.core.trace.optix.device import intrinsics, params, thin_fast_programs, thin_fast_rich_programs
from raywarp.core.trace.optix.device.program_module import HIT_PROGRAMS
from raywarp.core.trace.optix.device.thin_fast_programs import FastPrograms
from raywarp.core.trace.optix.pipeline import ModuleRecord
from raywarp.core.trace.optix.wavefront import WavefrontRenderer, inline_fast_tier
from raywarp.scene import (
  AlphaMode,
  Camera,
  InstanceKind,
  Light,
  Material,
  OpenPbrExtras,
  RaywarpExt,
  SceneBuilder,
  Slot,
  TextureRef,
)

CPU = wp.get_device("cpu")


def _tx(pos: tuple[float, float, float]) -> np.ndarray:
  m = np.eye(4, dtype=np.float32)
  m[:3, 3] = pos
  return m


def _look_xform(pos: tuple[float, float, float], target: tuple[float, float, float]) -> np.ndarray:
  fwd = np.asarray(target, dtype=np.float64) - np.asarray(pos, dtype=np.float64)
  fwd = fwd / math.sqrt(float(np.dot(fwd, fwd)))
  right = np.cross(fwd, np.array([0.0, 0.0, 1.0], dtype=np.float64))
  right = right / math.sqrt(float(np.dot(right, right)))
  up = np.cross(right, fwd)
  xf = np.zeros((3, 4), dtype=np.float32)
  xf[:, :3] = np.stack([right, up, -fwd], axis=1)
  xf[:, 3] = pos
  return xf


def _build_scene(
  *,
  coat: float = 0.0,
  textured: bool = False,
  reflective: bool = False,
  translucent: bool = False,
  glass: bool = False,
  nlight: int = 2,
  lamp_radius: float = 0.0,
) -> rw.scene.Scene:
  b = SceneBuilder()
  textures = ()
  if textured:
    # Spatially varying checkerboard so upload-time constant-texture folding keeps it as a texture.
    img = np.full((8, 8, 4), 200, dtype=np.uint8)
    img[::2, ::2, :3] = 120
    img[1::2, 1::2, :3] = 120
    tex_id = b.add_texture(img)
    textures = ((Slot.BASE_COLOR, TextureRef(tex_id)),)
  m_floor = b.add_material(Material(base_color=(0.7, 0.7, 0.65), specular_roughness=0.55))
  if glass:
    m_obj = b.add_material(
      Material(
        base_color=(0.95, 0.98, 1.0),
        specular_roughness=0.05,
        transmission_weight=1.0,
        specular_ior=1.5,
        coat_weight=coat,
        textures=textures,
      )
    )
  else:
    m_obj = b.add_material(
      Material(
        base_color=(0.8, 0.3, 0.2),
        specular_roughness=0.05 if reflective else 0.5,
        base_metalness=1.0 if reflective else 0.0,
        coat_weight=coat,
        coat_roughness=0.08,
        textures=textures,
        geometry_opacity=0.4 if translucent else 1.0,
        ext=RaywarpExt(alpha_mode=AlphaMode.BLEND) if translucent else RaywarpExt(),
      )
    )
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_obj)
  b.add_instance(InstanceKind.BOX, xform=_tx((0.9, 0.2, 0.3)), size=(0.25, 0.25, 0.25), material=m_floor)
  for k in range(nlight):
    if k == 0:
      b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0, color=(1.0, 0.98, 0.95)))
    else:
      b.add_light(Light.point((1.2 + 0.2 * k, -1.5, 2.0), intensity=20.0, color=(0.85, 0.9, 1.0), radius=lamp_radius))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  return b.build()


def _check_exposures(new: list[tuple[str, ModuleRecord]], programs: set[str], exposures: int) -> None:
  """`new`: one module of each program, or two where the exposure may lock inside a capture, which
  can create none. The two differ in the constants of the exposure's state and the outputs alone."""
  assert sorted(name for name, _ in new) == sorted(list(programs) * exposures)
  for program in programs:
    bounds = [set(rec.bound) for name, rec in new if name == program]
    if exposures == 2:
      assert len(bounds[0] - bounds[1]) == len(bounds[1] - bounds[0]) == 2


def _ctx_for(
  scene: rw.scene.Scene,
  settings: rw.RenderSettings,
  *,
  nworld: int = 1,
  res: tuple[int, int] = (32, 24),
  cameras: list[rw.CameraSpec] | None = None,
):
  with wp.ScopedDevice("cpu"):
    r = rw.Renderer(rw.upload(scene), nworld=nworld, cameras=cameras, resolution=res, settings=settings)
    try:
      ctx = r.context()
      out_bits = ctx.buffers.layout.bits
      assert out_bits == OutputLayout.of_word(ctx.effective.out_word).bits or ctx.effective.out_word == 0
      return ctx, out_bits
    finally:
      r.close()


# ---------------------------------------------------------------------------
# 1. FastLaunchParams & RichLaunchParams ABI ceiling & Barrett exactness
# ---------------------------------------------------------------------------


def test_fast_and_rich_launch_params_size_and_registers():
  """Direct `__constant__` `FastLaunchParams` & `RichLaunchParams` stay strictly below `7,800 B`
  (below OptiX's `8,192 B` `PARAMS_LIMIT` cliff), register caps match (80/96 fast, 72/96/128
  rich), and each kind of frame has its raygen."""
  fast_sz = thin_fast_programs.fast_params_size()
  rich_sz = thin_fast_rich_programs.rich_params_size()
  assert 0 < fast_sz <= 7680 < params.PARAMS_LIMIT
  assert 0 < rich_sz <= 7550 <= 7680 < params.PARAMS_LIMIT
  assert fast_sz % 4 == 0
  assert rich_sz % 4 == 0
  assert not hasattr(thin_fast_programs, "FastFrameData")

  assert thin_fast_programs.fast_max_registers(coated=False) == 80
  assert thin_fast_programs.fast_max_registers(coated=True) == 96

  assert thin_fast_rich_programs.rich_max_registers(program=thin_fast_rich_programs.RICH_REFL, coated=False) == 72
  assert thin_fast_rich_programs.rich_max_registers(program=thin_fast_rich_programs.RICH_BOUNCE, coated=False) == 96
  assert thin_fast_rich_programs.rich_max_registers(program=thin_fast_rich_programs.RICH_BOUNCE, coated=True) == 128
  assert thin_fast_rich_programs.rich_max_registers(program=thin_fast_rich_programs.RICH_GLASS, coated=False) == 96
  assert (
    thin_fast_rich_programs.rich_max_registers(program=thin_fast_rich_programs.RICH_REFL, coated=False, area_lights=True) == 128
  )

  assert thin_fast_programs.fast_raygen_name(textured=False, coated=False) == thin_fast_programs.FAST_PBR_NOTEX
  assert thin_fast_programs.fast_raygen_name(textured=False, coated=True) == thin_fast_programs.FAST_PBR_COAT_NOTEX
  assert thin_fast_programs.fast_raygen_name(textured=True, coated=False) == thin_fast_programs.FAST_PBR_TEX
  assert thin_fast_programs.fast_raygen_name(textured=True, coated=True) == thin_fast_programs.FAST_PBR_COAT_TEX


def test_fast_and_rich_bound_entries_determinism_and_invariance():
  """`fast_bound_entries` & `rich_bound_entries` are deterministic, match raw ABI bytes, stay
  invariant across resolution/`nworld`/`nlight`/pointer/`offset` changes, and reflect invariant
  mode/bitmask fields."""
  p = thin_fast_programs.FastLaunchParams()
  p.trace_flags = THIN_SINGLE_CAM
  p.single_cam_w = 512
  p.single_cam_h = 512
  p.tiles_x = 64
  p.tiles_per_world = 8192
  p.nunit = 64
  p.nray = 512 * 512
  p.total_threads = 64 * 8192 * 32
  p.lit.nlight = 2
  p.offset = wp.int64(0)

  b1 = thin_fast_programs.fast_bound_entries(p)
  assert b1 == thin_fast_programs.fast_bound_entries(p)
  assert len(b1) == len(thin_fast_programs._FAST_BOUND_FIELDS)
  assert [off for off, _ in b1] == sorted(off for off, _ in b1)

  raw = bytes(struct_mirror(p))
  for off, hx in b1:
    val = bytes.fromhex(hx)
    assert len(val) == 4
    assert raw[off : off + 4] == val

  # Changing resolution, nworld, nlight, offset, or Barrett params MUST NOT change bound entries!
  p.single_cam_w = 1920
  p.single_cam_h = 1080
  p.tiles_x = 240
  p.tiles_per_world = 240 * 270
  p.nunit = 512
  p.nray = 1920 * 1080
  p.total_threads = 512 * 240 * 270 * 32
  p.lit.nlight = 12
  p.offset = wp.int64(1 << 20)
  p.barrett_m_tiles = wp.uint32(12345)
  p.barrett_s_tiles = wp.uint32(39)
  assert thin_fast_programs.fast_bound_entries(p) == b1

  p.env.params.skip_display = 1
  assert thin_fast_programs.fast_bound_entries(p) != b1

  # Verify RichLaunchParams bound entries invariance & sensitivity too.
  rp = thin_fast_rich_programs.RichLaunchParams()
  rp.trace_flags = THIN_SINGLE_CAM
  rp.cam_model = CAM_PINHOLE
  rp.spp = 1
  rp.single_cam_w = 512
  rp.single_cam_h = 512
  rp.nunit = 64
  rp.nray = 512 * 512
  rb1 = thin_fast_rich_programs.rich_bound_entries(rp)
  assert len(rb1) == len(thin_fast_rich_programs._RICH_BOUND_FIELDS)
  rp.single_cam_w = 1280
  rp.single_cam_h = 720
  rp.nunit = 128
  rp.lit.nlight = 8
  rp.aux_ptrs = wp.uint64(0x1000)
  assert thin_fast_rich_programs.rich_bound_entries(rp) == rb1
  rp.cam_model = CAM_DISTORTION
  assert thin_fast_rich_programs.rich_bound_entries(rp) != rb1
  rp.spp = 2
  rb_spp2 = thin_fast_rich_programs.rich_bound_entries(rp)
  assert rb_spp2 != rb1
  rp.trace_flags |= THIN_REFLECT
  rp.geo.rt.reflection_shadows = 1
  assert thin_fast_rich_programs.rich_bound_entries(rp) != rb1


def test_barrett_params_exact_across_divisors():
  """`barrett_params(d)` reproduces exact floor division `x // d` for power-of-2 and arbitrary
  divisors across edge dividends up to `2^31 - 1`."""
  divisors = (1, 2, 3, 4, 5, 7, 9, 16, 64, 65, 100, 128, 255, 1024, 8192, 262_144, 1920 * 1080)
  for d in divisors:
    m, s = thin_fast_programs.barrett_params(d)
    assert 0 <= m < (1 << 32)
    samples = [0, 1, d - 1, d, d + 1, 2 * d - 1, 2 * d, 1_000_000, (1 << 31) - 1]
    for x in samples:
      if x < 0:
        continue
      got = (x >> s) if m == 0 else ((x * m) >> s)
      assert got == x // d, f"d={d} x={x}: got {got}, expected {x // d} (m={m}, s={s})"
  with pytest.raises(ValueError, match="positive"):
    thin_fast_programs.barrett_params(0)


# ---------------------------------------------------------------------------
# 3. Offline sm_86 PTX verification for lean core `thin_fast`
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("program", [thin_fast_programs.FAST_PBR_COAT_TEX, HIT_PROGRAMS])
def test_fast_ptx_holds_its_programs_and_no_calls(program: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  """The PTX of a raygen holds that raygen alone, the hit programs' PTX every other program; neither
  uses stack memory, prints, or calls functions. The raygen traces 1 camera ray and has 4 shadow-ray
  sites (budgeted or not, any-hit in one world or all)."""
  if intrinsics.include_dir() is None:
    pytest.skip("OptiX SDK headers are not installed")
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path))
  text = ptx.get(thin_fast_programs.FastPrograms(program)).decode()
  entries = re.findall(r"\.visible\s+\.entry\s+(\w+)", text)
  if program == HIT_PROGRAMS:
    assert {"__miss__render", "__closesthit__triangle", *thin_fast_programs.fast_anyhit_programs()} <= set(entries)
    assert not any(name.startswith("__raygen__") for name in entries)
  else:
    assert entries == [program]
    assert len(re.findall(r"_optix_trace_typed", text)) == 1
    assert len(re.findall(r"_optix_hitobject_traverse", text)) == 4
    assert re.search(r"\bld\.const\b", text) is not None  # launch parameters read as constants
  assert ".local" not in text and "vprintf" not in text
  assert [line for line in text.splitlines() if re.search(r"\bcall(?:\.uni)?\b", line) and "_optix_" not in line] == []


# ---------------------------------------------------------------------------
# 4. Host 2-module isolation (`thin_fast` vs lazy `thin_fast_rich`) & replay
# ---------------------------------------------------------------------------


class _FakePipelineTable(optix_fake.FakeTable):
  """Extends `optix_fake.FakeTable` with SBT header packing and launch size recording."""

  def __init__(self) -> None:
    super().__init__()
    self.launch_sizes: list[int] = []
    self.launch_pipelines: list[int] = []

  def optixSbtRecordPackHeader(self, group: int, header_ptr: int) -> int:
    return api.SUCCESS

  def optixLaunch(
    self, pipeline: int, stream: int, params: int, size: int, sbt: object, width: int, height: int, depth: int
  ) -> int:
    self.launch_sizes.append(size)
    self.launch_pipelines.append(pipeline)
    return super().optixLaunch(pipeline, stream, params, size, sbt, width, height, depth)


class _FakePipelineContext(optix_fake.FakeContext):
  """Extends `optix_fake.FakeContext` with program-group, module-record, and pipeline stubs."""

  def __init__(self) -> None:
    super().__init__()
    self.raygens: list[tuple[str, ModuleRecord]] = []  # the raygen modules created
    self.linked_pipelines: list[int] = []

  def program_group(self, desc: api.ProgramGroupDesc, payload: api.PayloadType | None = None) -> OptixObject:
    return OptixObject(next(self._handles), "")

  def builtin_is_module(self, mco, pco, bo) -> int:
    return next(self._handles)

  def pipeline(self, pco, plo, groups) -> OptixObject:
    h = next(self._handles)
    self.linked_pipelines.append(h)
    return OptixObject(h, "")


def _install_full_fake(monkeypatch: pytest.MonkeyPatch) -> tuple[_FakePipelineTable, _FakePipelineContext]:
  table = _FakePipelineTable()
  ctx = _FakePipelineContext()
  optix_fake.STREAM.device = CPU
  monkeypatch.setattr(api, "table", lambda: table)
  monkeypatch.setattr(api, "accumulate_stack_sizes", lambda _handles, _pipe: (0, 0, 0))
  monkeypatch.setattr(api, "compute_stack_sizes", lambda _stack, *_args: (0, 0, 0))
  monkeypatch.setattr(thin_optix, "set_stack_size", lambda *_args: None)
  monkeypatch.setattr(accel, "device_context", lambda _dev: ctx)
  monkeypatch.setattr(wp, "get_stream", lambda device=None: optix_fake.STREAM)
  monkeypatch.setattr(wp, "synchronize_stream", lambda stream=None: None)
  monkeypatch.setattr(OptixObject, "destroy", lambda self: None)

  monkeypatch.setattr(modules, "_MODULES", {})
  monkeypatch.setattr(ptx, "get", lambda source: source.program.encode())

  def fake_create(dev_ctx: _FakePipelineContext, code: bytes, record: ModuleRecord) -> OptixObject:
    if code.decode() != HIT_PROGRAMS:
      dev_ctx.raygens.append((code.decode(), record))
    return OptixObject(next(dev_ctx._handles), "")

  monkeypatch.setattr(modules, "create", fake_create)
  return table, ctx


@pytest.mark.slow  # exercises full 2-module lazy rich pipeline & graph replay matrix (~12 s cold on CPU)
def test_two_module_split_lazy_rich_and_graph_replay(monkeypatch: pytest.MonkeyPatch):
  """Phase 1 (core 1-SPP `FAST` + geometry-only) compiles ONLY `thin_fast` (0 `thin_fast_rich`
  PTX compiles, `_rich_pipeline is None`). Phase 2 (`BALANCED` refl, `QUALITY` glass, thread-per-
  sample `aa.spp=2`, distortion, extra AOVs) lazily compiles `thin_fast_rich` ONCE, reuses cached
  bound modules across resolution/`nworld` changes, and replays via `RenderGraph` `trace()`."""
  table, fake_ctx = _install_full_fake(monkeypatch)
  fast_settings = rw.RenderSettings().replace(rw.FAST)
  balanced_settings = rw.RenderSettings()
  quality_settings = rw.RenderSettings().replace(rw.QUALITY)
  spp2_settings = fast_settings.replace({"aa.spp": 2})

  uncoated_scene = _build_scene(coat=0.0, textured=False)
  core_variants = [
    ("uncoated", uncoated_scene, fast_settings, 2, (32, 24), thin_fast_programs.FAST_PBR_NOTEX, 80, True),
    # Resolution & nworld change MUST reuse the cached bound OptiX module!
    ("uncoated_res_change", uncoated_scene, fast_settings, 5, (64, 48), thin_fast_programs.FAST_PBR_NOTEX, 80, False),
    ("coated", _build_scene(coat=0.6), fast_settings, 2, (32, 24), thin_fast_programs.FAST_PBR_COAT_NOTEX, 96, True),
    ("textured", _build_scene(textured=True), fast_settings, 3, (40, 20), thin_fast_programs.FAST_PBR_TEX, 80, True),
    (
      "coat_tex",
      _build_scene(coat=0.6, textured=True),
      fast_settings,
      4,
      (16, 16),
      thin_fast_programs.FAST_PBR_COAT_TEX,
      96,
      True,
    ),
    (
      "depth_only",
      uncoated_scene,
      fast_settings.replace(outputs=rw.Outputs.of("depth")),
      2,
      (32, 24),
      thin_fast_programs.FAST_PBR_NOTEX,
      80,
      True,
    ),
  ]

  with wp.ScopedDevice("cpu"):
    # --- Phase 1: Core 1-SPP `FAST` MUST NEVER compile or instantiate `thin_fast_rich`! ---
    for label, sc, settings, nworld, (w, h), expected_rg, expected_regs, expect_new_mod in core_variants:
      gpu = rw.upload(sc)
      r = rw.Renderer(gpu, nworld=nworld, resolution=(w, h), settings=settings)
      try:
        ctx = r.context()
        frame = r.debug.frame(None)
        optix_scene = accel.OptixScene(gpu, nworld, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used)
        optix_scene.write(frame, visibility=False)
        optix_scene.build(optix_fake.STREAM)
        tracer = thin_optix.OptixThinTracer(optix_scene, CPU)
        wf = WavefrontRenderer(CPU, tracer, scene=optix_scene)
        seed = wp.zeros(1, dtype=wp.int32, device=CPU)

        mods_before = len(fake_ctx.raygens)
        before = len(table.launches)
        wf.render(ctx, frame, seed)
        assert len(table.launches) - before == 1, f"{label}: expected 1 optixLaunch"
        expected_threads = nworld * ((w + 7) // 8) * ((h + 3) // 4) * 32
        assert table.launches[-1] == expected_threads
        assert table.launch_sizes[-1] == thin_fast_programs.fast_params_size() <= 7800
        assert tracer._rich_pipeline is None, f"{label}: core FAST must never create _rich_pipeline!"

        if expect_new_mod:
          new = fake_ctx.raygens[mods_before:]
          _check_exposures(new, {expected_rg}, 1 if label == "depth_only" else 2)
          assert {(rec.max_registers, len(rec.bound)) for _, rec in new} == {(expected_regs, 13)}
        else:
          assert len(fake_ctx.raygens) == mods_before, f"{label}: resolution/nworld change must reuse cached module!"

        pipe = tracer._fast_pipeline
        assert pipe is not None
        token = pipe.last_token
        assert token is not None and token.startswith(f"{expected_rg}#")
        assert table.launch_pipelines[-1] == pipe.pipelines[token].handle

        # Second frame hits params cache + bound module cache.
        wf.render(ctx, frame, seed)
        assert len(table.launches) - before == 2
        assert table.launch_pipelines[-1] == pipe.pipelines[token].handle
        lp_buf = pipe._params_buf[(token, 1)].numpy().tobytes()
        assert len(ctypes.create_string_buffer(lp_buf, len(lp_buf))) == thin_fast_programs.fast_params_size()
        wf.close()
      finally:
        r.close()

    # The rich programs were never compiled: 4 raygens for RGB at both states of the exposure, and
    # one again for depth alone.
    assert len(fake_ctx.raygens) == 9
    assert {name for name, _ in fake_ctx.raygens} == set(thin_fast_programs.FAST_RAYGENS) - {thin_fast_programs.FAST_ALPHA_TAIL}

    # --- Phase 2: Lazy `thin_fast_rich` variants (refl, glass, spp=2, dist, AOVs) ---
    refl_scene = _build_scene(reflective=True)
    dist_cams = [rw.CameraSpec(fovy=60.0, distortion=(-0.2, 0.05, 0.0, 0.0))]
    # Each sample lights its surfaces in one launch and traces their shadow rays in the next; the
    # walk through glass leaves the surfaces behind it to three more pairs, then the reflections.
    refl, shadow = thin_fast_rich_programs.RICH_REFL, thin_fast_rich_programs.RICH_SHADOW
    glass, walk = thin_fast_rich_programs.RICH_GLASS, thin_fast_rich_programs.RICH_GLASS_WALK
    refl_launches = (refl, shadow, thin_fast_rich_programs.RICH_BOUNCE)
    glass_launches = (glass, shadow, walk, *(glass, shadow) * 3, thin_fast_rich_programs.RICH_GLASS_BOUNCE)
    rich_variants = [
      (
        "balanced_refl",
        refl_scene,
        balanced_settings,
        None,
        2,
        (32, 24),
        1,
        thin_fast_rich_programs.RICH_BOUNCE,
        96,
        True,
        refl_launches,
      ),
      # Resolution/nworld change on identical BALANCED refl config reuses cached bound rich module!
      (
        "balanced_refl_res",
        refl_scene,
        balanced_settings,
        None,
        4,
        (64, 48),
        1,
        thin_fast_rich_programs.RICH_BOUNCE,
        96,
        False,
        refl_launches,
      ),
      (
        "quality_glass",
        _build_scene(glass=True),
        quality_settings,
        None,
        1,
        (32, 24),
        1,
        thin_fast_rich_programs.RICH_GLASS_BOUNCE,
        128,
        True,
        glass_launches,
      ),
      (
        "spp2_thread_per_sample",
        uncoated_scene,
        spp2_settings,
        None,
        2,
        (32, 24),
        2,
        thin_fast_rich_programs.RICH_REFL,
        72,
        True,
        (refl, shadow) * 4,
      ),
      (
        "spp3_thread_per_sample",
        uncoated_scene,
        fast_settings.replace({"aa.spp": 3}),
        None,
        2,
        (32, 24),
        3,
        thin_fast_rich_programs.RICH_REFL,
        72,
        True,
        (refl, shadow) * 9,
      ),
      (
        "spp2_ray_dof",
        uncoated_scene,
        spp2_settings.replace({"post.dof_aperture": 0.05}),
        None,
        2,
        (32, 24),
        2,
        thin_fast_rich_programs.RICH_REFL,
        72,
        True,  # the lens is a constant of the programs
        (refl, shadow) * 4,
      ),
      (
        "spp2_dist",
        uncoated_scene,
        spp2_settings,
        dist_cams,
        2,
        (32, 24),
        2,
        thin_fast_rich_programs.RICH_REFL,
        72,
        True,
        (refl, shadow) * 4,
      ),
      (
        "distortion_cam",
        uncoated_scene,
        fast_settings,
        dist_cams,
        2,
        (32, 24),
        1,
        thin_fast_rich_programs.RICH_REFL,
        72,
        True,
        (refl, shadow),
      ),
      (
        "extra_aovs",
        uncoated_scene,
        fast_settings.replace(outputs=rw.Outputs.of("rgb", "normal", "albedo", "position")),
        None,
        2,
        (32, 24),
        1,
        thin_fast_rich_programs.RICH_REFL,
        72,
        True,
        (refl, shadow),
      ),
    ]
    for label, sc, settings, cams, nworld, (w, h), spp, expected_rg, expected_regs, expect_new_mod, launched in rich_variants:
      gpu = rw.upload(sc)
      r = rw.Renderer(gpu, nworld=nworld, cameras=cams, resolution=(w, h), settings=settings)
      try:
        ctx = r.context()
        frame = r.debug.frame(None)
        if ctx.history is not None:
          r._begin_history(ctx.history, frame)  # as `Renderer.render` before the pixel programs
        optix_scene = accel.OptixScene(gpu, nworld, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used)
        optix_scene.write(frame, visibility=False)
        optix_scene.build(optix_fake.STREAM)
        tracer = thin_optix.OptixThinTracer(optix_scene, CPU)
        wf = WavefrontRenderer(CPU, tracer, scene=optix_scene)
        seed = wp.zeros(1, dtype=wp.int32, device=CPU)

        mods_before = len(fake_ctx.raygens)
        before = len(table.launches)
        wf.render(ctx, frame, seed)
        pipe = tracer._rich_pipeline
        assert pipe is not None
        program_of = {linked.handle: token.split("#")[0] for token, linked in pipe.pipelines.items()}
        assert tuple(program_of[h] for h in table.launch_pipelines[before:]) == launched, label
        expected_threads = nworld * ((w + 7) // 8) * ((h + 3) // 4) * 32  # each sample has its launches
        threads = zip(launched, table.launches[before:], strict=True)
        assert {count for program, count in threads if program in {refl, shadow}} <= {expected_threads}
        assert table.launches[before] == expected_threads
        assert table.launch_sizes[-1] == thin_fast_rich_programs.rich_params_size() <= 7800
        assert tracer._fast_pipeline is None, f"{label}: rich route must not create _fast_pipeline!"
        if spp > 1:
          assert tracer._spp_accum is not None, f"{label}: thread-per-sample spp={spp} must allocate spp_accum!"

        if expect_new_mod:
          new = fake_ctx.raygens[mods_before:]
          _check_exposures(new, set(launched), 1 if label == "quality_glass" else 2)
          assert {rec.max_registers for name, rec in new if name == expected_rg} == {expected_regs}
          assert {len(rec.bound) for _, rec in new} == {len(thin_fast_rich_programs._RICH_BOUND_FIELDS)}
        else:
          assert len(fake_ctx.raygens) == mods_before, f"{label}: res/nworld change must reuse cached rich module!"

        token = pipe.last_token
        assert token is not None and token.startswith(f"{launched[-1]}#")
        assert table.launch_pipelines[-1] == pipe.pipelines[token].handle

        wf.close()
      finally:
        r.close()

  rich = {name for name, _ in fake_ctx.raygens[9:]}
  assert rich == set(thin_fast_rich_programs.RICH_RAYGENS)


def test_the_settings_share_the_hit_programs(monkeypatch: pytest.MonkeyPatch):
  """Two sets of constants ask for two raygen modules and one module of hit programs."""
  asked: list[modules.Job] = []
  monkeypatch.setattr(modules, "load", lambda _ctx, jobs: asked.extend(jobs))
  scene = SimpleNamespace(
    ctx=None, has_world_curves=False, has_shared_curves=False, primitive_types=(), shared_primitive_types=()
  )
  pipe = thin_optix.OptixThinFastRichPipeline(scene, CPU)  # pyrefly: ignore[bad-argument-type]
  source = thin_fast_rich_programs.RichPrograms(thin_fast_rich_programs.RICH_RAYGENS[0])
  params = thin_fast_rich_programs.RichLaunchParams()
  for value in ("00000000", "01000000"):
    pipe.create_modules([(source, 96)], params, ((0, value),), prelink_locked_exposure=False)
  assert len({job for job in asked if job[0] == source}) == 2
  assert len({job for job in asked if job[0] != source}) == 1


def test_recorded_launches_keep_their_own_parameters(monkeypatch: pytest.MonkeyPatch):
  """Frames of two states A and B, each rendered, then recorded, then replayed in any order between
  the frames of a third one: every replay launches with the parameters of its own recording, which
  are written once."""
  from raywarp.core.trace.optix.device import params as params_lib
  from raywarp.core.trace.optix.device.thin_fast_programs import FastLaunchParams

  _install_full_fake(monkeypatch)
  capturing = [False]
  monkeypatch.setattr(thin_optix, "device_caps", lambda _d: SimpleNamespace(capturing=lambda: capturing[0]))
  monkeypatch.setattr(thin_optix._OptixBoundPipelineBase, "_ensure_pipeline", lambda *_a: "raygen")
  stores = [0]
  real_launch = wp.launch

  def counting_launch(kernel, *args, **kwargs):
    stores[0] += kernel is params_lib.store_words
    return real_launch(kernel, *args, **kwargs)

  monkeypatch.setattr(wp, "launch", counting_launch)
  launched: list[int] = []
  word = type(struct_mirror(FastLaunchParams())).nray.offset // 4
  monkeypatch.setattr(
    thin_optix.OptixThinFastPipeline,
    "dispatch",
    lambda _s, _stream, _token, _n, buf: launched.append(int(buf.numpy()[0, word])),
  )
  pipe = object.__new__(thin_optix.OptixThinFastPipeline)
  pipe._destroyed = True
  pipe.device, pipe._params_size = CPU, thin_fast_programs.fast_params_size()
  pipe._params_buf, pipe._stored = {}, {}
  replays: list[Callable[[wp.Stream], None]] = []

  def render(nray: int, *, record: bool = False) -> None:
    params = FastLaunchParams()
    params.nray = nray
    capturing[0] = record
    pipe.launch(
      FastPrograms("raygen"), params, 64, lambda _p, make_launch: replays.append(make_launch()), max_registers=1, bound=()
    )
    capturing[0] = False

  with wp.ScopedDevice("cpu"):
    render(1)
    render(2)
    render(1, record=True)
    render(2, record=True)
    a, b = replays
    assert launched == [1, 2] and stores[0] == 4  # recording stores the parameters and launches nothing
    a(optix_fake.STREAM)
    b(optix_fake.STREAM)
    render(3)
    render(3, record=True)
    c = replays[2]
    for replay in (c, a, c, b, a):
      replay(optix_fake.STREAM)
    render(3)
  assert launched == [1, 2, 1, 2, 3, 3, 1, 3, 2, 1, 3]
  assert stores[0] == 6  # one per recording, and one per change of the frames rendered directly


def test_fast_srgb8_and_specular_occlusion_accuracy():
  """`color.srgb_oetf_fast8` stays `< 0.15 / 255` LSB (`PSNR > 62 dB`) across `[0, 1]`, and
  `ambient.specular_occlusion` is bit-exact `1.0` at `ao == 1.0` and `< 1e-5` error for `ao < 1`."""
  from raywarp.core.kernels import ambient
  from raywarp.core.post.grading import color

  @wp.kernel(enable_backward=False)
  def _eval_srgb(xs: wp.array1d[wp.float32], ref_out: wp.array1d[wp.float32], fast_out: wp.array1d[wp.float32]):
    i = wp.tid()
    x = xs[i]
    ref_out[i] = color.srgb_oetf(x)
    fast_out[i] = color.srgb_oetf_fast8(x)

  @wp.kernel(enable_backward=False)
  def _eval_so(
    novs: wp.array1d[wp.float32],
    aos: wp.array1d[wp.float32],
    alphas: wp.array1d[wp.float32],
    out: wp.array1d[wp.float32],
  ):
    i = wp.tid()
    out[i] = ambient.specular_occlusion(novs[i], aos[i], alphas[i])

  xs_np = np.linspace(0.0, 1.0, 4096, dtype=np.float32)
  with wp.ScopedDevice("cpu"):
    xs = wp.array(xs_np, dtype=wp.float32, device=CPU)
    ref_w = wp.empty_like(xs)
    fast_w = wp.empty_like(xs)
    wp.launch(_eval_srgb, dim=len(xs_np), inputs=[xs], outputs=[ref_w, fast_w], device=CPU)
    ref = ref_w.numpy()
    fast = fast_w.numpy()
    max_lsb = float(np.max(np.abs(fast - ref))) * 255.0
    assert max_lsb < 0.15, f"srgb_oetf_fast8 max error {max_lsb:.4f} LSB >= 0.15"
    q_ref = np.floor(ref * 255.0 + 0.5).astype(np.float64)
    q_fast = np.floor(fast * 255.0 + 0.5).astype(np.float64)
    mse = float(np.mean((q_fast - q_ref) ** 2))
    psnr = 10.0 * math.log10(255.0**2 / max(mse, 1e-12))
    assert psnr > 62.0, f"srgb_oetf_fast8 u8 PSNR {psnr:.2f} dB <= 62 dB"

    # Specular occlusion: bit-exact 1.0 at ao=1.0, and < 1e-5 for ao in [0, 0.999]
    novs_np = np.array([0.001, 0.1, 0.5, 0.9, 1.0, 0.2, 0.7, 0.05], dtype=np.float32)
    aos_np = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.25, 0.6, 0.95], dtype=np.float32)
    alphas_np = np.array([0.01, 0.25, 0.5, 0.8, 1.0, 0.1, 0.4, 0.8], dtype=np.float32)
    out_w = wp.empty(len(novs_np), dtype=wp.float32, device=CPU)
    wp.launch(
      _eval_so,
      dim=len(novs_np),
      inputs=[
        wp.array(novs_np, dtype=wp.float32, device=CPU),
        wp.array(aos_np, dtype=wp.float32, device=CPU),
        wp.array(alphas_np, dtype=wp.float32, device=CPU),
      ],
      outputs=[out_w],
      device=CPU,
    )
    got = out_w.numpy()
    assert np.all(got[:5] == 1.0)
    expected = np.clip(
      np.power(novs_np[5:] + aos_np[5:], np.power(2.0, -16.0 * alphas_np[5:] - 1.0)) - 1.0 + aos_np[5:],
      0.0,
      1.0,
    )
    assert float(np.max(np.abs(got[5:] - expected))) < 1.0e-5


def test_auto_exposure_lock_during_cuda_graph_capture(monkeypatch: pytest.MonkeyPatch):
  """Regression test for B3: when locked auto-exposure can flip `skip_display: 1 -> 2` before
  Frame 1 enters `FrameGraphs.render()` capture (`FAST` on both `inline_fast`
  and `inline_rich`), Frame 0 pre-links `skip_display=2` outside capture so Frame 1 capture runs
  cleanly without an eager Frame 2; manual exposure and TAA presets skip the redundant prelink."""
  table, fake_ctx = _install_full_fake(monkeypatch)
  capturing_flag = [False]
  real_caps = thin_optix.device_caps(CPU)

  class _CapProxy:
    def capturing(self) -> bool:
      return capturing_flag[0]

    def __getattr__(self, name: str):
      return getattr(real_caps, name)

  monkeypatch.setattr(thin_optix, "device_caps", lambda _dev: _CapProxy())

  cases = [
    ("fast_auto_exp", _build_scene(), rw.RenderSettings().replace(rw.FAST), True, 1),
    (
      "fast_rich_auto_exp",
      _build_scene(reflective=True),
      rw.RenderSettings().replace(rw.FAST).replace({"reflections.enabled": True}),
      True,
      3,
    ),
    ("fast_manual_exp", _build_scene(), rw.RenderSettings().replace(rw.FAST).replace({"exposure.mode": "manual"}), False, 1),
    ("default_auto_exp", _build_scene(reflective=True), rw.RenderSettings(), True, 3),
    (
      "balanced_deferred_auto_exp",
      _build_scene(reflective=True),
      rw.RenderSettings().replace({"post.bloom_strength": 0.1}),
      False,
      3,
    ),
  ]
  with wp.ScopedDevice("cpu"):
    for label, sc, cfg, expect_prelink, expected_passes in cases:
      modules._MODULES.clear()  # noqa: SLF001
      gpu = rw.upload(sc)
      r = rw.Renderer(gpu, nworld=2, resolution=(32, 24), settings=cfg)
      try:
        ctx = r.context()
        frame = r.debug.frame(None)
        if cfg.exposure.mode == "auto":
          assert ctx.params.skip_display == 1
        optix_scene = accel.OptixScene(gpu, 2, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used)
        optix_scene.write(frame, visibility=False)
        optix_scene.build(optix_fake.STREAM)
        tracer = thin_optix.OptixThinTracer(optix_scene, CPU)
        wf = WavefrontRenderer(CPU, tracer, scene=optix_scene)
        seed = wp.zeros(1, dtype=wp.int32, device=CPU)

        mods_before = len(fake_ctx.raygens)
        wf.render(ctx, frame, seed)
        expected_mods = expected_passes * (2 if expect_prelink else 1)
        assert len(fake_ctx.raygens) == mods_before + expected_mods, f"{label}: unexpected module creates"
        pipe = tracer._fast_pipeline if label in ("fast_auto_exp", "fast_manual_exp") else tracer._rich_pipeline
        assert pipe is not None
        tok_unlocked = pipe.last_token
        assert tok_unlocked is not None

        if expect_prelink:
          # Direct capture on Frame 1 with locked `skip_display=2` (NO eager Frame 2!) must work!
          r._hold.left_out = "display"  # noqa: SLF001
          r._params.skip_display = 2  # noqa: SLF001
          r._changed()  # noqa: SLF001
          ctx_locked = r.context()
          assert ctx_locked.params.skip_display == 2
          capturing_flag[0] = True
          before, built = len(table.launches), len(fake_ctx.raygens)
          wf.render(ctx_locked, frame, seed)
          capturing_flag[0] = False
          assert len(table.launches) - before == expected_passes, f"{label}: Frame 1 locked capture failed"
          assert len(fake_ctx.raygens) == built, f"{label}: a later frame built a module"
          tok_locked = pipe.last_token
          assert tok_locked is not None and tok_locked != tok_unlocked
        elif cfg.exposure.mode == "auto":
          # TAA / deferred presets do not lock inline on Frame 1; eager Frame 2 links lazily.
          r._hold.left_out = "display"  # noqa: SLF001
          r._params.skip_display = 2  # noqa: SLF001
          r._changed()  # noqa: SLF001
          ctx_locked = r.context()
          wf.render(ctx_locked, frame, seed)
          capturing_flag[0] = True
          before, built = len(table.launches), len(fake_ctx.raygens)
          wf.render(ctx_locked, frame, seed)
          capturing_flag[0] = False
          assert len(table.launches) - before == expected_passes
          assert len(fake_ctx.raygens) == built, f"{label}: a later frame built a module"
        built = len(fake_ctx.raygens)
        for _ in range(3):
          wf.render(r.context(), frame, seed)
        assert len(fake_ctx.raygens) == built, f"{label}: frames after the first ones built a module"
        wf.close()
      finally:
        r.close()


def test_gi_rays_prepare_prelinks_thin_optix_for_cached_gi_capture(monkeypatch: pytest.MonkeyPatch):
  """Regression test for B4: `ProbeTracer.prepare()` must pre-link BOTH
  `__raygen__trace_closest_batch` and `__raygen__trace_shadow_batch` (and capture param buffers)
  outside capture so disk-cached GI + `gi.update_every=1` inside `r.capture()` does not crash."""
  _table, _fake_ctx = _install_full_fake(monkeypatch)
  capturing_flag = [False]
  real_caps = thin_optix.device_caps(CPU)

  class _CapProxy:
    def capturing(self) -> bool:
      return capturing_flag[0]

    def __getattr__(self, name: str):
      return getattr(real_caps, name)

  monkeypatch.setattr(thin_optix, "device_caps", lambda _dev: _CapProxy())

  from raywarp.core.trace.optix.device.thin_programs import THIN_CLOSEST_BATCH, THIN_SHADOW_BATCH
  from raywarp.core.trace.optix.dispatch import build_wavefront_structs
  from raywarp.core.trace.optix.gi_rays import ProbeTracer

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(_build_scene())
    cfg = rw.RenderSettings().replace(rw.BALANCED).replace({"gi.enabled": True, "gi.update_every": 1})
    r = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=cfg)
    try:
      ctx = r.context()
      frame = r.debug.frame(None)
      optix_scene = accel.OptixScene(gpu, 1, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used)
      optix_scene.write(frame, visibility=False)
      optix_scene.build(optix_fake.STREAM)
      tracer = thin_optix.OptixThinTracer(optix_scene, CPU)
      wf = WavefrontRenderer(CPU, tracer, scene=optix_scene)
      probe_tracer = ProbeTracer(wf, ctx, frame)

      # Simulate disk-cached GI restore on Frame 0: `prepare()` runs outside capture, not `probe()`.
      probe_tracer.prepare(4096)
      pipe = tracer.pipeline()
      assert THIN_CLOSEST_BATCH in pipe.pipelines
      assert THIN_SHADOW_BATCH in pipe.pipelines
      assert (THIN_CLOSEST_BATCH, 1, True) in pipe._params_buf  # noqa: SLF001
      assert (THIN_SHADOW_BATCH, 1, True) in pipe._params_buf  # noqa: SLF001

      # Launching both raygens inside capture must NOT attempt linking or fail.
      capturing_flag[0] = True
      geo = build_wavefront_structs(ctx, frame, optix_scene)[0]
      rays = wf._gi_scratch()  # noqa: SLF001
      tracer.trace_closest_batch(ctx, frame, geo, 0, rays.closest, max_count=64)
      tracer.trace_shadow_batch(ctx, frame, geo, 0, rays.shadow, max_count=64)
      capturing_flag[0] = False
      wf.close()
    finally:
      r.close()


def test_optix_uniform_multicam_8x4_tile_dispatch(monkeypatch: pytest.MonkeyPatch):
  """4 uniform-resolution cameras dispatch via coherent 8x4 tiles across `(world, cam, tile)` on
  both `thin_fast` and `thin_fast_rich`, while mixed-res cameras fall back to flat dispatch."""
  table, _fake_ctx = _install_full_fake(monkeypatch)
  cams_4 = [
    rw.CameraSpec(fovy=60.0, resolution=(32, 24)),
    rw.CameraSpec(fovy=60.0, resolution=(32, 24)),
    rw.CameraSpec(fovy=60.0, resolution=(32, 24)),
    rw.CameraSpec(fovy=60.0, resolution=(32, 24)),
  ]
  cams_mixed = [
    rw.CameraSpec(fovy=60.0, resolution=(32, 24)),
    rw.CameraSpec(fovy=60.0, resolution=(16, 16)),
  ]
  with wp.ScopedDevice("cpu"):
    for sc, cfg, cams, expected_threads in [
      (_build_scene(), rw.RenderSettings().replace(rw.FAST), cams_4, 2 * 4 * ((32 + 7) // 8) * ((24 + 3) // 4) * 32),
      (_build_scene(reflective=True), rw.RenderSettings(), cams_4, 2 * 4 * ((32 + 7) // 8) * ((24 + 3) // 4) * 32),
      (_build_scene(), rw.RenderSettings().replace(rw.FAST), cams_mixed, 2 * (32 * 24 + 16 * 16)),
    ]:
      gpu = rw.upload(sc)
      r = rw.Renderer(gpu, nworld=2, resolution=(32, 24), cameras=cams, settings=cfg)
      try:
        ctx = r.context()
        frame = r.debug.frame(None)
        optix_scene = accel.OptixScene(gpu, 2, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used)
        optix_scene.write(frame, visibility=False)
        optix_scene.build(optix_fake.STREAM)
        tracer = thin_optix.OptixThinTracer(optix_scene, CPU)
        wf = WavefrontRenderer(CPU, tracer, scene=optix_scene)
        before = len(table.launches)
        wf.render(ctx, frame, wp.zeros(1, dtype=wp.int32, device=CPU))
        assert table.launches[before] == expected_threads
        wf.close()
      finally:
        r.close()


# ---------------------------------------------------------------------------
# 5. Sprint-6E visual-parity hooks (rough glass jitter, tinted shadows, sky_sh)
# ---------------------------------------------------------------------------


def test_rich_rough_transmit_dir_removed_for_zero_glass_stipple():
  """Issue A: `_rich_rough_transmit_dir` (1-SPP IGN jitter on refracted glass) is removed so
  OptiX matches Wavefront/SW cleanly without unfiltered glass stipple."""
  assert not hasattr(thin_fast_rich_programs, "_rich_rough_transmit_dir")


def test_glass_tinted_shadows_bound_toggle_and_sky_sh_parity():
  """Coloured glass alone tints shadows, which compiles nothing (`RichLaunchParams.tinted_shadows`),
  and the lobes' ambient light takes the sky once: seen directly by its visible share, not again
  through the probes."""
  from raywarp.core.kernels import ambient
  from raywarp.core.kernels.abi import toggles as k_toggles
  from raywarp.core.kernels.wf_common import THIN_TINTED_SHADOWS
  from raywarp.core.trace.optix.dispatch import _wavefront_trace_flags

  # Red stained glass -> tinted_shadows=True; neutral gray glass -> tinted_shadows=False.
  def _glass_scene(color: tuple[float, float, float]) -> rw.scene.Scene:
    b = SceneBuilder()
    m_floor = b.add_material(Material(base_color=(0.7, 0.7, 0.65), specular_roughness=0.55))
    m_glass = b.add_material(
      Material(
        base_color=color,
        transmission_color=color,
        specular_roughness=0.05,
        transmission_weight=1.0,
        specular_ior=1.5,
      )
    )
    b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_floor)
    b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_glass)
    b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
    b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
    return b.build()

  q_cfg = rw.RenderSettings().replace(rw.QUALITY)
  with wp.ScopedDevice("cpu"):
    for color, expect_tinted in (((0.95, 0.14, 0.14), True), ((0.95, 0.95, 0.95), False)):
      gpu = rw.upload(_glass_scene(color))
      r = rw.Renderer(gpu, nworld=1, resolution=(32, 24), settings=q_cfg)
      try:
        ctx = r.context()
        assert ctx.effective.translucent_shadows is True
        assert ctx.effective.tinted_shadows is expect_tinted
        flags = _wavefront_trace_flags(ctx, None, centred=False)
        assert bool(flags & THIN_TINTED_SHADOWS) is expect_tinted
      finally:
        r.close()

  rp_on = thin_fast_rich_programs.RichLaunchParams()
  rp_off = thin_fast_rich_programs.RichLaunchParams()
  rp_on.tinted_shadows = 1
  assert thin_fast_rich_programs.rich_bound_entries(rp_on) == thin_fast_rich_programs.rich_bound_entries(rp_off)

  from raywarp.core.kernels.abi.structs import EnvironmentArrays, env_lookup
  from raywarp.core.kernels.generic import concrete
  from raywarp.core.trace.optix.device import thin_fast_common as _tf_common

  @wp.kernel(enable_backward=False)
  @concrete(
    env=EnvironmentArrays,
    fenv=_tf_common.FastEnvironmentArrays,
    renv=_tf_common.RichEnvironmentArrays,
  )
  def _cmp_lobe(
    env: EnvironmentArrays,
    fenv: _tf_common.FastEnvironmentArrays,
    renv: _tf_common.RichEnvironmentArrays,
    probes_in: wp.array1d[wp.vec4],
    ref_out: wp.array1d[wp.vec3],
    fast_out: wp.array1d[wp.vec3],
    rich_out: wp.array1d[wp.vec3],
  ):
    i = wp.tid()
    n = wp.vec3(0.0, 0.0, 1.0)
    v = wp.normalize(wp.vec3(0.3, -0.4, 0.85))
    nov = wp.max(wp.dot(n, v), 1.0e-4)
    fill = wp.vec3(0.05, 0.05, 0.05)
    pr = probes_in[i]
    ao_macro = 0.8
    bounce = ambient.gi_bounce_radiance(env, 0, n, pr)
    e, yaw, scale = env_lookup(env, 0)
    sky = ambient.prefiltered_at(env, e, yaw, v, n, 0.16, 0.4, 0.01) * scale
    r_occ = (sky * pr[3] + bounce) * ambient.specular_occlusion(nov, 0.9 * ao_macro, 0.16)
    f_occ = thin_fast_programs._fast_lobe_ambient_bounce(fenv, 0, n, v, nov, 0.16, 0.4, fill, pr, bounce, 0.9, ao_macro, 0.01)
    ri_occ, _ri_un = thin_fast_rich_programs._rich_lobe_ambient_bounce(
      renv, 0, n, v, nov, 0.16, 0.4, fill, pr, bounce, 0.9, ao_macro, 0.01
    )
    ref_out[i] = r_occ
    fast_out[i] = f_occ
    rich_out[i] = ri_occ

  from raywarp.core.trace import frame_structs
  from raywarp.scene.lighting import rig as lighting_rig

  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.4))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  lighting_rig.add_environment(b, np.full((16, 32, 3), 2.5, dtype=np.float32), intensity=1.0, rotation=0.0)
  sc_env = b.build()
  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(sc_env)
    r = rw.Renderer(gpu, nworld=1, resolution=(16, 16), settings=rw.RenderSettings())
    try:
      ctx = r.context()
      env = frame_structs.environment(ctx, r.debug.frame(None))
      env.bits = env.bits | (k_toggles.SETTING_GI | k_toggles.SETTING_ENV_LIT)
      env.params.rt.flags = env.params.rt.flags | (k_toggles.GI | k_toggles.ENV_LIT)
      probes_np = np.array(
        [
          [0.4, 0.3, 0.2, 0.0],
          [1.6, 1.4, 1.2, 0.35],
          [2.4, 2.2, 2.0, 0.7],
          [3.0, 2.8, 2.6, 1.0],
        ],
        dtype=np.float32,
      )
      ref_w = wp.empty(4, dtype=wp.vec3, device=CPU)
      fast_w = wp.empty(4, dtype=wp.vec3, device=CPU)
      rich_w = wp.empty(4, dtype=wp.vec3, device=CPU)
      wp.launch(
        _cmp_lobe,
        dim=4,
        inputs=[
          env,
          _tf_common.fast_env_from(env),
          _tf_common.rich_env_from(env),
          wp.array(probes_np, dtype=wp.vec4, device=CPU),
        ],
        outputs=[ref_w, fast_w, rich_w],
        device=CPU,
      )
      ref_v = ref_w.numpy()
      assert np.all(ref_v > 0.0)
      np.testing.assert_allclose(fast_w.numpy(), ref_v, atol=1e-5, rtol=1e-5)
      np.testing.assert_allclose(rich_w.numpy(), ref_v, atol=1e-5, rtol=1e-5)
    finally:
      r.close()


@pytest.mark.slow  # constructs ~50 CPU Renderers across all dispatch tiers (~5 s warm / ~84 s cold)
def test_inline_fast_tier_routing_matrix():
  """`inline_fast_tier` routes core 1-SPP opaque pinhole PBR & geometry-only to `"fast"`,
  and `BALANCED` reflections / `QUALITY` glass / multi-SPP / distortion / extra AOVs to `"rich"`."""
  fast = rw.RenderSettings().replace(rw.FAST)
  manual = fast.replace({"exposure.mode": "manual"})
  balanced = rw.RenderSettings()
  quality = rw.RenderSettings().replace(rw.QUALITY)

  # Core `"fast"`: FAST uncoated, manual, coated, textured(aniso=1), depth+seg, geometry-only,
  # contact_ao, nlight=4 (budget > 0 relaxed for nlight <= 16).
  ctx, bits = _ctx_for(_build_scene(), fast)
  assert ctx.settings.deferred_display() and ctx.params.skip_display == 1
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  ctx, bits = _ctx_for(_build_scene(), manual)
  assert not ctx.settings.deferred_display() and ctx.params.skip_display == 0
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  ctx, bits = _ctx_for(_build_scene(coat=0.6), fast)
  assert ctx.effective.clearcoat and ctx.effective.coat_layer
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  ctx, bits = _ctx_for(_build_scene(textured=True), fast)
  assert ctx.effective.textures and ctx.effective.anisotropy == 1
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  ctx, bits = _ctx_for(_build_scene(), fast.replace(outputs=rw.Outputs.of("rgb", "depth", "seg")))
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  # Geometry-only depth / depth+seg routes to core `"fast"`!
  ctx, bits = _ctx_for(_build_scene(), fast.replace(outputs=rw.Outputs.of("depth")))
  assert not ctx.effective.any_rgb
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"
  ctx, bits = _ctx_for(_build_scene(), fast.replace(outputs=rw.Outputs.of("depth", "seg")))
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  # Contact AO and nlight=4 (budget > 0 <= 16 lights) stay on core `"fast"`!
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"lighting.contact_ao": 0.5, "outputs": rw.Outputs.of("rgb", "depth")}))
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"
  ctx, bits = _ctx_for(_build_scene(nlight=4), fast)
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"

  # Lazy `"rich"`: BALANCED untextured reflective (even with anisotropy=8 since textures=False!)
  ctx, bits = _ctx_for(_build_scene(reflective=True), balanced)
  assert not ctx.effective.textures
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"
  # BALANCED untextured with explicit anisotropy=8 still routes to `"rich"` (not Wavefront!)
  ctx, bits = _ctx_for(_build_scene(reflective=True), balanced.replace({"surfaces.anisotropy": 8}))
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"

  # Lazy `"rich"`: BALANCED & QUALITY glass (TAA + contact_ao + bloom + sun reflection shadows!)
  ctx, bits = _ctx_for(_build_scene(glass=True), balanced)
  assert ctx.effective.transparency and ctx.effective.transmissive
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"
  ctx, bits = _ctx_for(_build_scene(glass=True), quality)
  assert ctx.settings.taa_enabled() and ctx.effective.reflection_shadows == 1
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"
  ctx, bits = _ctx_for(_build_scene(translucent=True), balanced)
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  # Simple non-refractive alpha-blended geoms on FAST (e.g. Franka mocap_target) stay in `"fast"`,
  # while real transmissive/refractive glass on FAST still routes to `"rich"`.
  ctx, bits = _ctx_for(_build_scene(translucent=True), fast)
  assert ctx.effective.transparency and not ctx.effective.transmissive
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"
  ctx, bits = _ctx_for(_build_scene(glass=True), fast)
  assert ctx.effective.transmissive
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  # Lazy `"rich"`: thread-per-sample multi-SPP (`aa.spp=2`, `aa.spp=4`)
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"aa.spp": 2}))
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"aa.spp": 4}))
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  ctx, bits = _ctx_for(_build_scene(reflective=True), balanced.replace({"aa.spp": 2}))
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"

  # Lazy `"rich"`: non-pinhole distortion & fisheye cameras & extra first-hit/surface AOVs
  ctx, bits = _ctx_for(
    _build_scene(),
    fast,
    cameras=[rw.CameraSpec(fovy=60.0, distortion=(-0.2, 0.05, 0.0, 0.0))],
  )
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  ctx, bits = _ctx_for(
    _build_scene(),
    fast,
    cameras=[rw.CameraSpec(fovy=120.0, projection="fisheye")],
  )
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  for aov in ("normal", "albedo", "position", "uv", "roughness", "metallic", "emission", "material"):
    ctx, bits = _ctx_for(_build_scene(), fast.replace(outputs=rw.Outputs.of("rgb", aov)))
    assert inline_fast_tier(ctx, out_bits=bits) == "rich", f"AOV {aov!r} should route to rich"

  # Lazy `"rich"`: BALANCED LTC area lights (`rect`, `sphere`, `disk`, `tube`),
  # plus OpenPBR `specular_weight` & `diffuse_roughness` (EON)!
  area_light_specs = (
    ("rect", Light.rect((0.0, 0.0, 2.0), (0.0, 0.0, -1.0), 1.0, 1.0, intensity=15.0)),
    ("sphere", Light.sphere((0.5, -0.5, 1.8), 0.25, intensity=15.0)),
    ("disk", Light.disk((0.0, 0.0, 2.0), (0.0, 0.0, -1.0), 0.4, intensity=15.0)),
    ("tube", Light.tube((0.0, 0.0, 2.0), (1.0, 0.0, 0.0), 1.2, 0.1, intensity=15.0)),
  )
  for shape_name, area_light in area_light_specs:
    b = SceneBuilder()
    m_fl = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5))
    b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_fl)
    b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_fl)
    b.add_light(area_light)
    b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
    sc_area = b.build()
    ctx, bits = _ctx_for(sc_area, balanced)
    assert ctx.effective.area_lights, f"{shape_name}: expected eff.area_lights=True under BALANCED"
    assert inline_fast_tier(ctx, out_bits=bits) == "rich", f"{shape_name}: BALANCED LTC should route to rich"

  b_sw = SceneBuilder()
  m_sw = b_sw.add_material(Material(base_color=(0.7, 0.3, 0.2), specular_roughness=0.4, specular_weight=0.35))
  b_sw.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_sw)
  b_sw.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b_sw.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  ctx, bits = _ctx_for(b_sw.build(), fast)
  assert ctx.effective.specular_weight
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  b_eon = SceneBuilder()
  m_eon = b_eon.add_material(
    Material(
      base_color=(0.7, 0.5, 0.3),
      specular_roughness=0.6,
      extras=OpenPbrExtras(base_diffuse_roughness=0.8),
    )
  )
  b_eon.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_eon)
  b_eon.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b_eon.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  ctx, bits = _ctx_for(b_eon.build(), fast)
  assert ctx.effective.diffuse_roughness
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  # Lazy `"rich"`: light_grid (> 16 lights), textured anisotropy > 1, alpha_cutout, light_panels,
  # and bound-folded per-projection camera models (`OPENCV`, `FISHEYE`, `FTHETA`, `DOUBLE_SPHERE`).
  ctx, bits = _ctx_for(_build_scene(nlight=24), fast.replace({"lighting.light_grid": True, "shadows.max_casters": None}))
  assert ctx.effective.culling
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  ctx, bits = _ctx_for(_build_scene(textured=True), fast.replace({"surfaces.anisotropy": 4}))
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  b_cut = SceneBuilder()
  op_img = np.zeros((4, 4), dtype=np.uint8)
  op_img[:2, :] = 255
  tex_id = b_cut.add_texture(op_img)
  m_cut = b_cut.add_material(
    Material(
      base_color=(0.4, 0.7, 0.3),
      textures=((Slot.GEOMETRY_OPACITY, TextureRef(tex_id)),),
      ext=rw.scene.RaywarpExt(alpha_mode=rw.scene.AlphaMode.MASK, alpha_cutoff=0.5),
    )
  )
  b_cut.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_cut)
  b_cut.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b_cut.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  ctx, bits = _ctx_for(b_cut.build(), balanced)
  assert ctx.effective.alpha_cutout
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  b_panel = SceneBuilder()
  m_pan = b_panel.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.2, base_metalness=0.8))
  m_glow = b_panel.add_material(Material(base_color=(0.0, 0.0, 0.0), emission_luminance=200.0))
  b_panel.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_pan)
  b_panel.add_instance(InstanceKind.BOX, xform=_tx((0.0, 0.5, 2.0)), size=(0.5, 0.5, 0.02), material=m_glow)
  b_panel.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  ctx, bits = _ctx_for(b_panel.build(), balanced)
  assert ctx.effective.light_panels
  assert inline_fast_tier(ctx, out_bits=bits, has_reflective=True) == "rich"

  # Lazy `"rich"`: soft shadows, ray-traced DoF, and
  # rolling-shutter / motion-blur stay on single-launch inline `"rich"`!
  # Lamps without a size have no soft shadows, whatever the samples: `"fast"`.
  for rays in (4, 16):
    for lamp_radius, tier in ((0.1, "rich"), (0.0, "fast")):
      ctx, bits = _ctx_for(_build_scene(lamp_radius=lamp_radius), fast.replace({"shadows.samples": rays}))
      assert not ctx.effective.area_lights
      assert inline_fast_tier(ctx, out_bits=bits, max_rays_per_caster=rays) == tier
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"aa.spp": 2, "post.dof_aperture": 0.05}))
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  ctx, bits = _ctx_for(
    _build_scene(),
    fast.replace({"sensor.motion_blur": 0.5, "sensor.rolling_shutter": 0.5, "outputs": rw.Outputs.of("rgb", "motion")}),
  )
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  # Bound-folded camera projection specialization IDs (`_rich_cam_model_id`).
  from raywarp.core.trace.optix.wavefront import _rich_cam_model_id

  for cam_spec, expected_id in [
    (rw.CameraSpec(fovy=60.0), thin_optix.CAM_PINHOLE),
    (rw.CameraSpec(fovy=60.0, distortion=(-0.2, 0.05, 0.0, 0.0)), thin_fast_rich_programs.RICH_CAM_OPENCV),
    (rw.CameraSpec(fovy=120.0, projection="fisheye"), thin_fast_rich_programs.RICH_CAM_FISHEYE),
    (
      rw.CameraSpec(fovy=120.0, projection="ftheta", distortion=(0.0, 1.0, 0.0, 0.0, 0.0)),
      thin_fast_rich_programs.RICH_CAM_FTHETA,
    ),
    (
      rw.CameraSpec(fovy=120.0, projection="double_sphere", distortion=(-0.18, 0.59)),
      thin_fast_rich_programs.RICH_CAM_DOUBLE_SPHERE,
    ),
  ]:
    ctx, _bits = _ctx_for(_build_scene(), fast, cameras=[cam_spec])
    assert _rich_cam_model_id(ctx) == expected_id

  # Split-lighting AOVs, spp>1+glass, fog: `"rich"`; many lights without a grid: `"fast"`.
  for aov in ("direct", "indirect", "shadow"):
    ctx, bits = _ctx_for(_build_scene(), fast.replace(outputs=rw.Outputs.of("rgb", aov)))
    assert inline_fast_tier(ctx, out_bits=bits) == "rich", aov

  ctx, bits = _ctx_for(_build_scene(glass=True), balanced.replace({"aa.spp": 2}))
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"

  many = _build_scene(nlight=17)
  ctx, bits = _ctx_for(
    many, fast.replace({"lighting.light_grid": False, "lighting.max_exact": None, "shadows.max_casters": None})
  )
  assert not ctx.effective.light_cap
  assert inline_fast_tier(ctx, out_bits=bits) == "fast"
  # A cap on the lights shaded in full picks among them: `"rich"`.
  ctx, bits = _ctx_for(many, fast.replace({"lighting.light_grid": False}))
  assert 0 < ctx.effective.light_cap < 17
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
  ctx, bits = _ctx_for(_build_scene(), fast.replace({"atmosphere.haze": 0.1}))
  assert inline_fast_tier(ctx, out_bits=bits) == "rich"
