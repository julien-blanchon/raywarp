"""The inline OptiX programs, `fast` and `rich`: the size of their launch parameters, which of them
a frame takes (`inline_fast_tier`), their PTX and, on a fake OptiX, what frames compile."""

from __future__ import annotations

import contextlib
import dataclasses
import math
import re
from collections.abc import Callable, Generator, Sequence
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from fixtures import optix_fake

import raywarp as rw
from raywarp._base.warp_structs import struct_mirror
from raywarp.core.kernels import ambient
from raywarp.core.kernels.abi import toggles as k_toggles
from raywarp.core.kernels.abi.structs import EnvironmentArrays, env_lookup
from raywarp.core.kernels.generic import concrete
from raywarp.core.kernels.wf_common import CAM_PINHOLE, THIN_TINTED_SHADOWS
from raywarp.core.post.grading import color as grading_color
from raywarp.core.trace import frame_structs
from raywarp.core.trace.optix import accel, api, modules, pixel_versions, ptx, thin_optix
from raywarp.core.trace.optix.context import OptixObject
from raywarp.core.trace.optix.device import (
  hits,
  intrinsics,
  params,
  thin_fast_common,
  thin_fast_programs,
  thin_fast_rich_programs,
  thin_programs,
)
from raywarp.core.trace.optix.device.program_module import HIT_PROGRAMS
from raywarp.core.trace.optix.device.thin_fast_programs import FastLaunchParams, FastPrograms
from raywarp.core.trace.optix.dispatch import (
  _has_reflective,
  _max_rays_per_caster,
  _rich_cam_model_id,
  _wavefront_trace_flags,
  build_wavefront_structs,
  inline_fast_tier,
)
from raywarp.core.trace.optix.gi_rays import ProbeTracer
from raywarp.core.trace.optix.pipeline import ModuleRecord
from raywarp.core.trace.optix.wavefront import WavefrontRenderer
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
from raywarp.scene.lighting import rig as lighting_rig
from raywarp.settings.fields import OutputKind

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


def _scene(
  material: Material | None = None,
  *,
  lights: Sequence[Light] | None = None,
  nlight: int = 2,
  image: np.ndarray | None = None,
  slot: Slot = Slot.BASE_COLOR,
  environment: bool = False,
) -> rw.scene.Scene:
  """A floor, a box and a sphere of `material` (its `slot` textured with `image`) under a sun and
  `nlight` - 1 point lights, or under `lights`."""
  b = SceneBuilder()
  floor = b.add_material(Material(base_color=(0.7, 0.7, 0.65), specular_roughness=0.55))
  material = material or Material(base_color=(0.8, 0.3, 0.2), specular_roughness=0.5)
  if image is not None:
    material = material.with_texture(slot, TextureRef(b.add_texture(image)))
  b.add_instance(InstanceKind.PLANE, xform=_tx((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=floor)
  b.add_instance(InstanceKind.SPHERE, xform=_tx((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=b.add_material(material))
  b.add_instance(InstanceKind.BOX, xform=_tx((0.9, 0.2, 0.3)), size=(0.25, 0.25, 0.25), material=floor)
  sun = Light.sun((0.3, -0.4, -1.0), illuminance=5.0)
  points = [Light.point((1.2 + 0.2 * k, -1.5, 2.0), intensity=20.0) for k in range(1, nlight)]
  for light in [sun, *points] if lights is None else lights:
    b.add_light(light)
  b.add_camera("main", Camera(xform=_look_xform((0.0, -3.0, 1.2), (0.0, 0.0, 0.4)), focal_length=24.0))
  if environment:
    lighting_rig.add_environment(b, np.full((16, 32, 3), 2.5, dtype=np.float32), intensity=1.0, rotation=0.0)
  return b.build()


_CHECKER = np.full((8, 8, 4), 200, dtype=np.uint8)  # varies: a constant image would be folded into the material
_CHECKER[::2, ::2, :3] = 120
_HALF = np.zeros((4, 4), dtype=np.uint8)
_HALF[:2, :] = 255

COAT = Material(base_color=(0.8, 0.3, 0.2), specular_roughness=0.5, coat_weight=0.6, coat_roughness=0.08)
MIRROR = Material(base_color=(0.8, 0.3, 0.2), specular_roughness=0.05, base_metalness=1.0)
GLASS = Material(base_color=(0.95, 0.98, 1.0), specular_roughness=0.05, transmission_weight=1.0, specular_ior=1.5)
BLEND = Material(base_color=(0.8, 0.3, 0.2), geometry_opacity=0.4, ext=RaywarpExt(alpha_mode=AlphaMode.BLEND))
CUTOUT = Material(base_color=(0.4, 0.7, 0.3), ext=RaywarpExt(alpha_mode=AlphaMode.MASK, alpha_cutoff=0.5))

FAST = rw.RenderSettings().replace(rw.FAST)
BALANCED = rw.RenderSettings()
QUALITY = rw.RenderSettings().replace(rw.QUALITY)


@contextlib.contextmanager
def _renderer(scene: rw.scene.Scene, settings: rw.RenderSettings, **kwargs: object) -> Generator[rw.Renderer[None]]:
  """A CPU Renderer of `scene`, one world of 32 x 24 pixels unless `kwargs` say otherwise."""
  with (
    wp.ScopedDevice("cpu"),
    rw.Renderer(rw.upload(scene), settings=settings, **{"nworld": 1, "resolution": (32, 24), **kwargs}) as r,  # pyrefly: ignore[bad-argument-type]
  ):
    yield r


@contextlib.contextmanager
def _programs(r: rw.Renderer[None]) -> Generator[tuple[WavefrontRenderer, thin_optix.OptixThinTracer, accel.OptixScene]]:
  """The OptiX renderer, its tracer and structures over the scene of `r` (on the fake OptiX)."""
  ctx = r.context()
  scene = accel.OptixScene(r.scene, r.nworld, ctx.layout, device=CPU, mesh_used=ctx.tables.mesh_used)
  scene.write(r.debug.frame(None), visibility=False)
  scene.build(optix_fake.STREAM)
  tracer = thin_optix.OptixThinTracer(scene, CPU)
  wavefront = WavefrontRenderer(CPU, tracer, scene=scene)
  yield wavefront, tracer, scene
  wavefront.close()


def test_launch_parameters_stay_below_the_constant_memory_limit():
  """Over `PARAMS_LIMIT` OptiX copies the launch parameters onto every ray's stack."""
  assert params.PARAMS_LIMIT == 8192
  assert 0 < thin_programs.thin_params_size() <= 4256 <= thin_programs.THIN_PARAMS_LIMIT <= 8192
  assert 0 < thin_fast_programs.fast_params_size() <= 5500
  assert 0 < thin_fast_rich_programs.rich_params_size() <= 6400


def test_only_what_a_program_handles_is_bound():
  """OptiX compiles the `handled` words into a program and nothing else, with the values its
  launches store."""
  handled = pixel_versions.all_versions(120)[1].handled
  p = thin_fast_rich_programs.RichLaunchParams()
  p.handled = pixel_versions.handled_struct(handled)
  ((offset, value),) = pixel_versions.rich_bound_entries(handled)
  mirror = struct_mirror(p)
  assert offset == type(mirror).handled.offset
  assert bytes(mirror)[offset : offset + type(mirror).handled.size] == bytes.fromhex(value)


def test_barrett_params_exact_across_divisors():
  """`barrett_params(d)` reproduces exact floor division `x // d` for power-of-2 and arbitrary
  divisors across edge dividends up to `2^31 - 1`."""
  divisors = (1, 2, 3, 4, 5, 7, 9, 16, 64, 65, 100, 128, 255, 1024, 8192, 262_144, 1920 * 1080)
  for d in divisors:
    m, s = thin_fast_common.barrett_params(d)
    assert 0 <= m < (1 << 32)
    samples = [0, 1, d - 1, d, d + 1, 2 * d - 1, 2 * d, 1_000_000, (1 << 31) - 1]
    for x in samples:
      if x < 0:
        continue
      got = (x >> s) if m == 0 else ((x * m) >> s)
      assert got == x // d, f"d={d} x={x}: got {got}, expected {x // d} (m={m}, s={s})"
  with pytest.raises(ValueError, match="positive"):
    thin_fast_common.barrett_params(0)


@pytest.mark.parametrize("program", [thin_fast_programs.FAST_PBR_COAT_TEX, HIT_PROGRAMS])
def test_fast_ptx_holds_its_programs_and_no_calls(program: str, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
  """The PTX of a raygen holds that raygen alone, the hit programs' PTX every other program; neither
  uses stack memory, prints, or calls functions. The raygen has 2 camera-ray sites (the shared
  structure, the world's) and 4 shadow-ray sites (budgeted or not, any-hit in one world or all)."""
  if intrinsics.include_dir() is None:
    pytest.skip("OptiX SDK headers are not installed")
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path))
  text = ptx.get(thin_fast_programs.FastPrograms(program)).decode()
  entries = re.findall(r"\.visible\s+\.entry\s+(\w+)", text)
  if program == HIT_PROGRAMS:
    assert {"__miss__render", "__closesthit__triangle", *hits.anyhit_programs(cutouts=False)} <= set(entries)
    assert not any(name.startswith("__raygen__") for name in entries)
  else:
    assert entries == [program]
    assert len(re.findall(r"_optix_trace_typed", text)) == 2
    assert len(re.findall(r"_optix_hitobject_traverse", text)) == 4
    assert re.search(r"\bld\.const\b", text) is not None  # launch parameters read as constants
  assert ".local" not in text and "vprintf" not in text
  assert [line for line in text.splitlines() if re.search(r"\bcall(?:\.uni)?\b", line) and "_optix_" not in line] == []


class _FakePipelineTable(optix_fake.FakeTable):
  """`optix_fake.FakeTable` that packs shader binding table headers."""

  def optixSbtRecordPackHeader(self, group: int, header_ptr: int) -> int:
    return api.SUCCESS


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


@pytest.mark.parametrize(
  ("scene", "settings"),
  [(_scene(), FAST), (_scene(MIRROR), BALANCED), (_scene(), FAST.replace({"aa.spp": 2}))],
  ids=["fast", "reflections", "samples"],
)
def test_the_size_and_the_worlds_compile_nothing(monkeypatch: pytest.MonkeyPatch, scene, settings) -> None:
  """The first frame creates its raygen modules, a later one and another resolution or world count
  none."""
  table, fake_ctx = _install_full_fake(monkeypatch)
  created = []
  for nworld, resolution in ((2, (32, 24)), (5, (64, 48))):
    with _renderer(scene, settings, nworld=nworld, resolution=resolution) as r:
      with _programs(r) as (wavefront, tracer, _structures):
        for _ in range(2):
          wavefront.render(r.context(), r.debug.frame(None), wp.zeros(1, dtype=wp.int32, device=CPU))
          created.append(len(fake_ctx.raygens))
        assert table.launches[-1] > 0
        assert ("sums" in tracer._buffers) == (settings.aa.spp > 1)
  assert created[0] > 0 and len(set(created)) == 1


def test_the_settings_share_the_hit_programs(monkeypatch: pytest.MonkeyPatch):
  """Two versions ask for two raygen modules and one module of hit programs."""
  asked: list[modules.Job] = []
  monkeypatch.setattr(modules, "load", lambda _ctx, jobs: asked.extend(jobs))
  scene = SimpleNamespace(
    ctx=None, has_world_curves=False, has_shared_curves=False, primitive_types=(), shared_primitive_types=()
  )
  pipe = thin_optix.OptixThinFastRichPipeline(scene, CPU)  # pyrefly: ignore[bad-argument-type]
  refl = [v for v in pixel_versions.all_versions(120) if v.program == thin_fast_rich_programs.RICH_REFL]
  one, other = refl[:2]
  pipe.create_modules([one, other], thin_fast_rich_programs.RichLaunchParams())
  raygen = thin_fast_rich_programs.RichPrograms(thin_fast_rich_programs.RICH_REFL)
  assert len({job for job in asked if job[0] == raygen}) == 2
  assert len({job for job in asked if job[0] != raygen}) == 1


def test_recorded_launches_keep_their_own_parameters(monkeypatch: pytest.MonkeyPatch):
  """Frames of two states A and B, each rendered, then recorded, then replayed in any order between
  the frames of a third one: every replay launches with the parameters of its own recording, which
  are written once."""
  _install_full_fake(monkeypatch)
  capturing = [False]
  monkeypatch.setattr(thin_optix, "device_caps", lambda _d: SimpleNamespace(capturing=lambda: capturing[0]))
  monkeypatch.setattr(thin_optix._OptixBoundPipelineBase, "_ensure_pipeline", lambda *_a: "raygen")
  stores = [0]
  real_launch = wp.launch

  def counting_launch(kernel, *args, **kwargs):
    stores[0] += kernel is params.store_words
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
    p = FastLaunchParams()
    p.nray = nray
    capturing[0] = record
    job = (FastPrograms("raygen"), ModuleRecord(max_registers=1))
    pipe.launch_job(job, p, 64, lambda _p, make_launch: replays.append(make_launch()))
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


@wp.kernel(enable_backward=False)
def _srgb(xs: wp.array1d[wp.float32], exact_out: wp.array1d[wp.float32], fast_out: wp.array1d[wp.float32]):
  i = wp.tid()
  exact_out[i] = grading_color.srgb_oetf(xs[i])
  fast_out[i] = grading_color.srgb_oetf_fast8(xs[i])


def test_the_fast_srgb_curve_is_exact_to_eight_bits() -> None:
  xs = wp.array(np.linspace(0.0, 1.0, 4096, dtype=np.float32), device=CPU)
  exact_w, fast_w = wp.empty_like(xs), wp.empty_like(xs)
  wp.launch(_srgb, dim=len(xs), inputs=[xs], outputs=[exact_w, fast_w], device=CPU)
  exact, fast = exact_w.numpy(), fast_w.numpy()
  assert float(np.max(np.abs(fast - exact))) * 255.0 < 0.15
  error = np.floor(fast * 255.0 + 0.5).astype(np.float64) - np.floor(exact * 255.0 + 0.5).astype(np.float64)
  assert 10.0 * math.log10(255.0**2 / max(float(np.mean(error**2)), 1e-12)) > 62.0  # PSNR [dB]


@wp.kernel(enable_backward=False)
def _occlusion(rows: wp.array1d[wp.vec3], out: wp.array1d[wp.float32]):
  i = wp.tid()
  out[i] = ambient.specular_occlusion(rows[i][0], rows[i][1], rows[i][2])


def test_specular_occlusion_follows_the_formula() -> None:
  """Lagarde's fit, and exactly 1 where nothing is occluded."""
  nov = np.array([0.001, 0.1, 0.5, 0.9, 1.0, 0.2, 0.7, 0.05], np.float32)
  ao = np.array([1.0, 1.0, 1.0, 1.0, 1.0, 0.25, 0.6, 0.95], np.float32)
  alpha = np.array([0.01, 0.25, 0.5, 0.8, 1.0, 0.1, 0.4, 0.8], np.float32)
  out = wp.empty(len(nov), dtype=wp.float32, device=CPU)
  rows = wp.array(np.stack([nov, ao, alpha], 1), dtype=wp.vec3, device=CPU)
  wp.launch(_occlusion, dim=len(nov), inputs=[rows], outputs=[out], device=CPU)
  assert np.all(out.numpy()[:5] == 1.0)
  expected = np.clip(np.power(nov + ao, np.power(2.0, -16.0 * alpha - 1.0)) - 1.0 + ao, 0.0, 1.0)
  assert float(np.max(np.abs(out.numpy()[5:] - expected[5:]))) < 1.0e-5


@pytest.fixture
def capturing(monkeypatch: pytest.MonkeyPatch) -> list[bool]:
  """[whether the device records a graph], set by the test."""
  flag = [False]
  real = thin_optix.device_caps(CPU)

  class _Caps:
    def capturing(self) -> bool:
      return flag[0]

    def __getattr__(self, name: str) -> object:
      return getattr(real, name)

  monkeypatch.setattr(thin_optix, "device_caps", lambda _dev: _Caps())
  return flag


@pytest.mark.parametrize(
  ("material", "settings"),
  [
    (None, FAST),
    (MIRROR, FAST.replace({"reflections.enabled": True})),
    (MIRROR, BALANCED),
    (MIRROR, BALANCED.replace({"post.bloom_strength": 0.1})),
  ],
  ids=["fast", "fast_reflections", "balanced", "bloom"],
)
def test_the_locked_exposure_compiles_nothing(
  monkeypatch: pytest.MonkeyPatch, capturing: list[bool], material, settings
) -> None:
  """The exposure that locks after frame 0 (`skip_display`: 1, then 2) needs no other program: frame
  1 may run inside a capture, where none can be built."""
  table, fake_ctx = _install_full_fake(monkeypatch)
  with _renderer(_scene(material), settings, nworld=2) as r:
    frame, seed = r.debug.frame(None), wp.zeros(1, dtype=wp.int32, device=CPU)
    assert r.context().params.skip_display == 1
    with _programs(r) as (wavefront, _tracer, _structures):
      wavefront.render(r.context(), frame, seed)
      built, launched = len(fake_ctx.raygens), len(table.launches)
      assert built > 0
      r._hold.left_out = "display"
      r._params.skip_display = 2
      r._changed()
      assert r.context().params.skip_display == 2
      capturing[0] = True
      wavefront.render(r.context(), frame, seed)
      capturing[0] = False
      assert len(table.launches) == 2 * launched
      wavefront.render(r.context(), frame, seed)
  assert len(fake_ctx.raygens) == built


def test_a_captured_gi_update_builds_nothing(monkeypatch: pytest.MonkeyPatch, capturing: list[bool]) -> None:
  """`ProbeTracer.prepare` links the closest-hit and the shadow programs of a GI update: with a
  stored bake, the first update runs inside a capture, where nothing can be built (it crashed)."""
  _table, fake_ctx = _install_full_fake(monkeypatch)
  with _renderer(_scene(), BALANCED.replace({"gi.enabled": True, "gi.update_every": 1})) as r:
    ctx, frame = r.context(), r.debug.frame(None)
    with _programs(r) as (wavefront, tracer, structures):
      ProbeTracer(wavefront, ctx, frame).prepare(4096)
      linked = len(fake_ctx.linked_pipelines)
      capturing[0] = True
      geo = build_wavefront_structs(ctx, frame, structures)[0]
      rays = wavefront._gi_scratch()
      tracer.trace_closest_batch(ctx, frame, geo, 0, rays.closest, max_count=64)
      tracer.trace_shadow_batch(ctx, frame, geo, 0, rays.shadow, max_count=64)
      capturing[0] = False
  assert len(fake_ctx.linked_pipelines) == linked > 0


@pytest.mark.parametrize(
  ("material", "settings", "sizes", "threads"),
  [
    (None, FAST, [(32, 24)] * 4, 4 * 32 * 24),
    (MIRROR, BALANCED, [(32, 24)] * 4, 4 * 32 * 24),
    (None, FAST, [(30, 21)], 32 * 24),  # whole 8 x 4 tiles
    (None, FAST, [(32, 24), (16, 16)], 32 * 24 + 16 * 16),  # mixed sizes: a flat launch
  ],
)
def test_a_launch_covers_every_pixel_of_every_camera(
  monkeypatch: pytest.MonkeyPatch, material, settings, sizes, threads
) -> None:
  table, _ctx = _install_full_fake(monkeypatch)
  cameras = [rw.CameraSpec(fovy=60.0, resolution=size) for size in sizes]
  with _renderer(_scene(material), settings, nworld=2, cameras=cameras) as r:
    with _programs(r) as (wavefront, _tracer, _structures):
      wavefront.render(r.context(), r.debug.frame(None), wp.zeros(1, dtype=wp.int32, device=CPU))
  assert table.launches[0] == 2 * threads


@pytest.mark.parametrize(("color", "tinted"), [((0.95, 0.14, 0.14), True), ((0.95, 0.95, 0.95), False)])
def test_only_coloured_glass_tints_shadows(color: tuple[float, float, float], tinted: bool) -> None:
  glass = dataclasses.replace(GLASS, base_color=color, transmission_color=color)
  with _renderer(_scene(glass), QUALITY) as r:
    ctx = r.context()
    assert ctx.effective.translucent_shadows
    assert bool(_wavefront_trace_flags(ctx, None, centred=False) & THIN_TINTED_SHADOWS) is tinted


@wp.kernel(enable_backward=False)
@concrete(env=EnvironmentArrays, fenv=thin_fast_common.FastEnvironmentArrays, renv=thin_fast_common.RichEnvironmentArrays)
def _lobe_ambient(
  # In:
  env: EnvironmentArrays,
  fenv: thin_fast_common.FastEnvironmentArrays,
  renv: thin_fast_common.RichEnvironmentArrays,
  probes: wp.array1d[wp.vec4],
  # Out:
  ref_out: wp.array1d[wp.vec3],
  fast_out: wp.array1d[wp.vec3],
  rich_out: wp.array1d[wp.vec3],
):
  """A lobe's ambient light: the formula, and what each of the two programs computes."""
  i = wp.tid()
  n = wp.vec3(0.0, 0.0, 1.0)
  v = wp.normalize(wp.vec3(0.3, -0.4, 0.85))
  nov = wp.max(wp.dot(n, v), 1.0e-4)
  fill = wp.vec3(0.05, 0.05, 0.05)
  pr = probes[i]
  ao_macro = 0.8
  bounce = ambient.gi_bounce_radiance(env, 0, n, pr)
  e, yaw, scale = env_lookup(env, 0)
  sky = ambient.prefiltered_at(env, e, yaw, v, n, 0.16, 0.4, 0.01) * scale
  ref_out[i] = (sky * pr[3] + bounce) * ambient.specular_occlusion(nov, 0.9 * ao_macro, 0.16)
  fast, _fast_unoccluded = thin_fast_common.lobe_ambient(fenv, 0, n, v, nov, 0.16, 0.4, fill, pr, bounce, 0.9, ao_macro, 0.01)
  fast_out[i] = fast
  rich, _rich_unoccluded = thin_fast_common.lobe_ambient(renv, 0, n, v, nov, 0.16, 0.4, fill, pr, bounce, 0.9, ao_macro, 0.01)
  rich_out[i] = rich


def test_lobes_take_the_sky_once() -> None:
  """The lobes' ambient light takes the sky by its visible share, not again through the probes."""
  probes = np.array([[0.4, 0.3, 0.2, 0.0], [1.6, 1.4, 1.2, 0.35], [2.4, 2.2, 2.0, 0.7], [3.0, 2.8, 2.6, 1.0]], np.float32)
  with _renderer(_scene(environment=True), BALANCED) as r:
    env = frame_structs.environment(r.context(), r.debug.frame(None))
    env.bits = k_toggles.SETTING_GI | k_toggles.SETTING_ENV_LIT
    env.params.rt.flags = env.params.rt.flags | (k_toggles.GI | k_toggles.ENV_LIT)
    structs = [env, thin_fast_common.fast_env_from(env), thin_fast_common.rich_env_from(env)]
    outputs = [wp.empty(len(probes), dtype=wp.vec3, device=CPU) for _ in range(3)]
    inputs = [*structs, wp.array(probes, dtype=wp.vec4, device=CPU)]
    wp.launch(_lobe_ambient, dim=len(probes), inputs=inputs, outputs=outputs, device=CPU)
  reference, fast, rich = (out.numpy() for out in outputs)
  assert np.all(reference > 0.0)
  np.testing.assert_allclose(fast, reference, atol=1e-5, rtol=1e-5)
  np.testing.assert_allclose(rich, reference, atol=1e-5, rtol=1e-5)


def _outputs(*names: OutputKind) -> dict[str, object]:
  return {"outputs": rw.Outputs.of(*names)}


def _camera(projection: str = "perspective", distortion: tuple[float, ...] | None = None, fovy: float = 120.0) -> rw.CameraSpec:
  return rw.CameraSpec(fovy=fovy, projection=projection, distortion=distortion)  # pyrefly: ignore[bad-argument-type]


_AREA_LIGHTS = {
  "rect": Light.rect((0.0, 0.0, 2.0), (0.0, 0.0, -1.0), 1.0, 1.0, intensity=15.0),
  "sphere": Light.sphere((0.5, -0.5, 1.8), 0.25, intensity=15.0),
  "disk": Light.disk((0.0, 0.0, 2.0), (0.0, 0.0, -1.0), 0.4, intensity=15.0),
  "tube": Light.tube((0.0, 0.0, 2.0), (1.0, 0.0, 0.0), 1.2, 0.1, intensity=15.0),
}
_NO_CAPS = {"lighting.max_exact": None, "shadows.max_casters": None}
_SOFT = [Light.point((1.4, -1.5, 2.0), intensity=20.0, radius=0.1)]
_PANEL = Material(base_color=(0.0, 0.0, 0.0), emission_luminance=200.0)

# What the frame has -> (scene, settings, cameras). The plain programs do not handle what is in
# _RICH: a frame of it that took them would render without it.
_PLAIN: dict[str, tuple[rw.scene.Scene, rw.RenderSettings]] = {
  "plain": (_scene(), FAST),
  "manual_exposure": (_scene(), FAST.replace({"exposure.mode": "manual"})),
  "coat": (_scene(COAT), FAST),
  "texture": (_scene(image=_CHECKER), FAST),
  "rgb_depth_seg": (_scene(), FAST.replace(_outputs("rgb", "depth", "seg"))),
  "depth": (_scene(), FAST.replace(_outputs("depth"))),
  "depth_seg": (_scene(), FAST.replace(_outputs("depth", "seg"))),
  "contact_ao": (_scene(), FAST.replace({"lighting.contact_ao": 0.5, **_outputs("rgb", "depth")})),
  "four_lights": (_scene(nlight=4), FAST),
  "blend": (_scene(BLEND), FAST),  # one translucent marker must not cost every pixel
  "sizeless_lamps_4_samples": (_scene(), FAST.replace({"shadows.samples": 4})),
  "sizeless_lamps_16_samples": (_scene(), FAST.replace({"shadows.samples": 16})),
  "many_lights_uncapped": (_scene(nlight=17), FAST.replace({"lighting.light_grid": False, **_NO_CAPS})),
}
_RICH: dict[str, tuple[rw.scene.Scene, rw.RenderSettings]] = {
  "reflections": (_scene(MIRROR), BALANCED),
  "reflections_anisotropy": (_scene(MIRROR), BALANCED.replace({"surfaces.anisotropy": 8})),
  "reflections_samples": (_scene(MIRROR), BALANCED.replace({"aa.spp": 2})),
  "glass_fast": (_scene(GLASS), FAST),
  "glass_balanced": (_scene(GLASS), BALANCED),
  "glass_quality": (_scene(GLASS), QUALITY),
  "glass_samples": (_scene(GLASS), BALANCED.replace({"aa.spp": 2})),
  "blend_balanced": (_scene(BLEND), BALANCED),
  "samples_2": (_scene(), FAST.replace({"aa.spp": 2})),
  "samples_4": (_scene(), FAST.replace({"aa.spp": 4})),
  "defocus": (_scene(), FAST.replace({"aa.spp": 2, "post.dof_aperture": 0.05})),
  "shutter": (
    _scene(),
    FAST.replace({"sensor.motion_blur": 0.5, "sensor.rolling_shutter": 0.5, **_outputs("rgb", "motion")}),
  ),
  "specular_weight": (_scene(Material(specular_roughness=0.4, specular_weight=0.35)), FAST),
  "diffuse_roughness": (_scene(Material(extras=OpenPbrExtras(base_diffuse_roughness=0.8))), FAST),
  "light_grid": (_scene(nlight=24), FAST.replace({"lighting.light_grid": True, "shadows.max_casters": None})),
  "light_cap": (_scene(nlight=17), FAST.replace({"lighting.light_grid": False})),
  "texture_anisotropy": (_scene(image=_CHECKER), FAST.replace({"surfaces.anisotropy": 4})),
  "cutout": (_scene(CUTOUT, image=_HALF, slot=Slot.GEOMETRY_OPACITY), BALANCED),
  "glowing_panel": (_scene(_PANEL, lights=[]), BALANCED),
  "soft_shadows_4": (_scene(lights=_SOFT), FAST.replace({"shadows.samples": 4})),
  "soft_shadows_16": (_scene(lights=_SOFT), FAST.replace({"shadows.samples": 16})),
  "haze": (_scene(), FAST.replace({"atmosphere.haze": 0.1})),
  **{f"{shape}_light": (_scene(lights=[light]), BALANCED) for shape, light in _AREA_LIGHTS.items()},
  **{
    name: (_scene(), FAST.replace(_outputs("rgb", name)))
    for name in (
      "normal",
      "albedo",
      "position",
      "uv",
      "roughness",
      "metallic",
      "emission",
      "material",
      "direct",
      "indirect",
      "shadow",
    )
  },
}


@pytest.mark.parametrize(
  ("scene", "settings", "tier"),
  [
    *(pytest.param(*frame, "fast", id=f"fast-{name}") for name, frame in _PLAIN.items()),
    *(pytest.param(*frame, "rich", id=f"rich-{name}") for name, frame in _RICH.items()),
  ],
)
def test_a_frame_takes_the_programs_that_handle_it(scene: rw.scene.Scene, settings: rw.RenderSettings, tier: str) -> None:
  with _renderer(scene, settings) as r:
    ctx = r.context()
    found = inline_fast_tier(
      ctx,
      out_bits=ctx.buffers.layout.bits,
      has_reflective=_has_reflective(ctx),
      max_rays_per_caster=_max_rays_per_caster(ctx),
    )
  assert found == tier


@pytest.mark.parametrize(
  ("camera", "model"),
  [
    (_camera(fovy=60.0), CAM_PINHOLE),
    (_camera(distortion=(-0.2, 0.05, 0.0, 0.0), fovy=60.0), thin_fast_rich_programs.RICH_CAM_OPENCV),
    (_camera("fisheye"), thin_fast_rich_programs.RICH_CAM_FISHEYE),
    (_camera("ftheta", (0.0, 1.0, 0.0, 0.0, 0.0)), thin_fast_rich_programs.RICH_CAM_FTHETA),
    (_camera("double_sphere", (-0.18, 0.59)), thin_fast_rich_programs.RICH_CAM_DOUBLE_SPHERE),
  ],
)
def test_a_lens_takes_its_own_camera_model(camera: rw.CameraSpec, model: int) -> None:
  with _renderer(_scene(), FAST, cameras=[camera]) as r:
    ctx = r.context()
    assert _rich_cam_model_id(ctx) == model
    tier = "fast" if model == CAM_PINHOLE else "rich"
    assert inline_fast_tier(ctx, out_bits=ctx.buffers.layout.bits) == tier
