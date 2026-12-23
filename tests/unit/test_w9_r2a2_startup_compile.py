"""W9-R2A2 Startup Latency, Background NVRTC Pre-Compiler & Compile-Time Gating Regression Tests.

Covers every startup/compile fix from the R2-A2 forensic audit:
1. Every rich program holds every light feature.
2. `surfaces.anisotropy` (`1 -> 4 -> 8 -> 16`) never invalidates GI `probe_key` or `gi_key`.
3. Warm `.rayw` load via `rw_usd.load(..., cache=...)` never imports `pxr`
   (`"pxr" not in sys.modules` in a clean subprocess), `bake_stretches` preserves `mesh_digests`
   and untouched mmap pools without copying them, and `emissive._fit_key` reuses `mesh_digests`.
4. `gas.build_static` and `gas.Accel.relocated` allocate zero dummy 8-byte `temp` buffers and
   sub-allocate static GAS outputs from contiguous shared arena slabs.
5. `wp.config.cuda_output` defaults to `"cubin"` on `raywarp.core` import while respecting
   explicit caller overrides (preventing 57s `ptxas` warm `(cached)` JIT stalls on Blackwell).
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from fixtures.optix_codegen import cuda_source

import raywarp as rw
from raywarp.core.pipeline import bake_keys
from raywarp.core.pipeline.upload import meshes as mesh_upload
from raywarp.core.shade.gi import groups as gi_groups
from raywarp.core.trace import frame_structs
from raywarp.core.trace.optix import api, gas
from raywarp.core.trace.optix.device import thin_fast_rich_programs
from raywarp.scene import Camera, InstanceKind, Light, Material, SceneBuilder, Slot, TextureRef
from raywarp.scene.model import ies as ies_io
from raywarp.scene.model.lights import Shaping
from raywarp.scene.model.types import LightKind

CPU = wp.get_device("cpu")
REPO = Path(__file__).resolve().parents[2]
IES_DIR = REPO / "tests" / "data" / "scenes" / "ies"
CUTOUTS_USDA = REPO / "tests" / "data" / "scenes" / "cutouts.usda"


def _tx(pos: tuple[float, float, float] = (0.0, 0.0, 0.0), scale: tuple[float, float, float] = (1.0, 1.0, 1.0)) -> np.ndarray:
  m = np.zeros((3, 4), dtype=np.float32)
  m[0, 0], m[1, 1], m[2, 2] = scale
  m[:, 3] = pos
  return m


def _textured_scene(
  *,
  reflective: bool = False,
  ies_n: int = 0,
  light_linking: bool = False,
  stretched: bool = False,
  emissive_panel: bool = False,
) -> rw.Scene:
  b = SceneBuilder()
  img = np.zeros((8, 8, 4), dtype=np.uint8)
  img[..., :3] = 160
  img[::2, ::2, 0] = 230
  img[..., 3] = 255
  tex = b.add_texture(img)
  mat = b.add_material(
    Material(
      base_color=(0.8, 0.8, 0.8),
      specular_roughness=0.15 if reflective else 0.75,
      textures=((Slot.BASE_COLOR, TextureRef(tex)),),
    )
  )
  pts = np.array(
    [
      [-0.5, -0.5, 0.0],
      [0.5, -0.5, 0.0],
      [0.5, 0.5, 0.0],
      [-0.5, 0.5, 0.0],
    ],
    dtype=np.float32,
  )
  tris = np.array([[0, 1, 2], [0, 2, 3]], dtype=np.int32)
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]], dtype=np.float32)
  mesh = b.add_mesh(pts, tris, uvs=uvs)
  b.add_instance(
    InstanceKind.MESH,
    mesh=mesh,
    material=mat,
    xform=_tx((0.0, 0.0, 0.0), scale=(2.0, 1.0, 1.0) if stretched else (1.0, 1.0, 1.0)),
  )
  if emissive_panel:
    m_em = b.add_material(Material(base_color=(1.0, 1.0, 1.0), emission_color=(1.0, 0.95, 0.9), emission_luminance=25.0))
    b.add_instance(InstanceKind.MESH, mesh=mesh, material=m_em, xform=_tx((0.0, 0.0, 2.5)))
  if ies_n > 0:
    down_txt = ies_io.read(str(IES_DIR / "downlight_1995.ies"))
    for k in range(ies_n):
      b.add_light(
        Light(
          kind=LightKind.SPHERE,
          intensity=200.0,
          radius=0.05,
          xform=_tx((float(k % 10) - 4.5, float(k // 10) - 2.0, 3.0)),
          shaping=Shaping(cone_angle=180.0, ies=down_txt, ies_normalize=True),
        )
      )
  else:
    b.add_light(Light.sun((0.2, -0.4, -1.0), illuminance=5.0))
  if light_linking:
    b.set_light_linking(light_link=[0x1], shadow_link=[0x1], inst_light_link=[0x1], inst_shadow_link=[0x1])
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.4))
  b.add_camera("main", Camera(xform=_tx((0.0, -3.0, 1.5)), focal_length=24.0))
  return b.build()


def test_each_rich_program_that_lights_holds_every_light_feature() -> None:
  """One program serves plain, IES, many-light and light-linked scenes. The glass walk only follows
  rays: it lights nothing."""
  for program in thin_fast_rich_programs.RICH_RAYGENS:
    source = cuda_source(thin_fast_rich_programs.build_rich(program))
    for feature in ("trace_shadow_linked", "rank_top", "ies_lib"):
      lights = program != thin_fast_rich_programs.RICH_GLASS_WALK
      assert (feature in source) == lights, f"{program}: {feature} should be {'in' if lights else 'out of'} the program"


# ---------------------------------------------------------------------------
# 3. GI `probe_key` & `gi_key` Invariance to `surfaces.anisotropy`
# ---------------------------------------------------------------------------


def test_anisotropy_change_does_not_invalidate_gi_probe_key_or_disk_key() -> None:
  """Toggling `surfaces.anisotropy` (`1 -> 4 -> 8 -> 16`) leaves `probe_key`/`gi_key` unchanged."""
  sc = _textured_scene(reflective=True)
  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    probe_keys = []
    disk_keys = []
    for aniso in (1, 4, 8, 16):
      cfg = (
        rw.RenderSettings()
        .replace(rw.BALANCED)
        .replace({"gi.enabled": True, "surfaces.anisotropy": aniso, "performance.traversal": "software"})
      )
      r = rw.Renderer(gpu, nworld=1, resolution=(24, 16), settings=cfg)
      try:
        ctx = r.context()
        frame = r.debug.frame(None)
        probe_keys.append(bake_keys.probe_key(ctx))
        see = np.ones(gpu.ninstance, dtype=np.int32)
        hid = np.zeros(gpu.ninstance, dtype=np.bool_)
        grps = gi_groups.Groups(1, digests=None, device=wp.get_device(CPU))
        dk = bake_keys.gi_key(ctx, frame, frame_structs.lights_struct(ctx, None), grps, see_host=see, hidden=hid)
        assert dk is not None
        disk_keys.append(dk.hexdigest())
      finally:
        r.close()
    assert len(set(probe_keys)) == 1, f"probe_key changed across anisotropy: {probe_keys}"
    assert len(set(disk_keys)) == 1, f"gi_key changed across anisotropy: {disk_keys}"


# ---------------------------------------------------------------------------
# 4. Warm `.rayw` Load: Zero `pxr` Import + `bake_stretches` Zero-Copy
# ---------------------------------------------------------------------------


def test_warm_rayw_usd_load_does_not_import_pxr_in_clean_subprocess(tmp_path: Path) -> None:
  """Warm `rw_usd.load(..., cache=...)` hits `.rayw` without ever importing `pxr`."""
  if not CUTOUTS_USDA.is_file():
    pytest.skip("cutouts.usda fixture missing")
  env = {**os.environ, "RAYWARP_CACHE_DIR": str(tmp_path)}

  # Cold pass populates `.rayw` in tmp_path.
  cold_code = (
    "import raywarp.formats.usd as rw_usd\n"
    f"sc = rw_usd.load({str(CUTOUTS_USDA)!r}, cache={str(tmp_path)!r})\n"
    "assert len(sc.instances) > 0\n"
  )
  subprocess.run([sys.executable, "-c", cold_code], env=env, cwd=REPO, check=True)

  # Warm pass in a brand-new Python process MUST NOT import `pxr`!
  warm_code = (
    "import json, sys\n"
    "import raywarp.formats.usd as rw_usd\n"
    f"sc = rw_usd.load({str(CUTOUTS_USDA)!r}, cache={str(tmp_path)!r})\n"
    "print(json.dumps({'pxr_loaded': 'pxr' in sys.modules, 'ninst': len(sc.instances)}))\n"
  )
  res = subprocess.run([sys.executable, "-c", warm_code], env=env, cwd=REPO, capture_output=True, text=True, check=True)
  info = json.loads(res.stdout.strip().splitlines()[-1])
  assert info["pxr_loaded"] is False, "Warm .rayw load leaked `import pxr`!"
  assert info["ninst"] > 0


def test_bake_stretches_keeps_the_pools_it_does_not_change() -> None:
  """An unmirrored stretch copies points only: the triangles and UVs stay the same buffers."""
  scene = _textured_scene(stretched=True, emissive_panel=True)
  baked, _xf = mesh_upload.bake_stretches_with_transforms(scene, scaled=True, report=scene.report, paths=["inst0", "inst1"])
  assert len(baked.meshes.points) > len(scene.meshes.points)
  assert np.shares_memory(baked.meshes.tris, scene.meshes.tris)
  assert np.shares_memory(baked.meshes.uvs, scene.meshes.uvs)


# ---------------------------------------------------------------------------
# 5. `gas.py`: Zero Dummy 8B Buffers & Shared Arena Slab Allocation
# ---------------------------------------------------------------------------


def test_gas_build_static_and_relocated_avoid_dummy_8b_allocs_and_use_shared_slabs(
  monkeypatch: pytest.MonkeyPatch,
) -> None:
  """`gas.build_static` over 50 meshes allocates O(1) arena slabs (zero per-mesh dummy 8-byte
  `temp` buffers), and `Accel.relocated` sets `temp=None, temp_bytes=0`."""
  alloc_sizes: list[int] = []
  orig_byte_buffer = gas.byte_buffer

  def tracked_byte_buffer(nbytes: int, device: wp.Device):
    alloc_sizes.append(nbytes)
    return orig_byte_buffer(nbytes, device)

  monkeypatch.setattr(gas, "byte_buffer", tracked_byte_buffer)
  monkeypatch.setattr(gas.wp, "get_stream", lambda _dev: SimpleNamespace(cuda_stream=0))
  monkeypatch.setattr(gas.wp, "synchronize_stream", lambda _s: None)

  class _FakeCtx:
    def __init__(self) -> None:
      self._h = 100

    def accel_sizes(self, _opts, _inputs):
      return SimpleNamespace(tempSizeInBytes=256, tempUpdateSizeInBytes=64, outputSizeInBytes=512)

    def accel_build(self, _stream, _opts, _inputs, _temp, _tbytes, _out, _obytes, emit):
      if emit is not None:
        # Write compacted size = 256 (< 512) directly into CPU sizes array at emit[0].result.
        import ctypes  # noqa: PLC0415

        ctypes.c_uint64.from_address(int(emit[0].result)).value = 256
      self._h += 1
      return self._h

    def accel_compact(self, _stream, handle, _out, _size):
      return handle + 10_000

  ctx = _FakeCtx()
  inputs = [(api.BuildInput(), ()) for _ in range(50)]
  with wp.ScopedDevice(CPU):
    gases = gas.build_static(ctx, inputs, device=CPU)  # type: ignore[arg-type]
    assert len(gases) == 50
    # 1 shared temp + 1 uncompacted slab + 1 compacted slab = 3 `byte_buffer` allocs (NOT 200!).
    assert len(alloc_sizes) == 3, f"expected 3 slab allocs for 50 meshes, got {len(alloc_sizes)}: {alloc_sizes}"
    assert 8 not in alloc_sizes, f"bogus 8B dummy buffer allocated: {alloc_sizes}"
    for g in gases:
      assert g.temp is None and g.temp_bytes == 0
      assert g.output_bytes == 256
      assert g.keep == ()

    # `Accel.relocated` allocates ZERO dummy 8B buffers!
    alloc_sizes.clear()
    blob = wp.zeros(16, dtype=wp.uint64, device=CPU)
    rel = gas.Accel.relocated(ctx, blob[:4], 32, 999, keep=(blob,), device=CPU)  # type: ignore[arg-type]
    assert alloc_sizes == []
    assert rel.temp is None and rel.temp_bytes == 0


# ---------------------------------------------------------------------------
# 6. Warm Warp CUDA `.cubin` Output Default (Prevents 57s `ptxas` JIT Bomb)
# ---------------------------------------------------------------------------


def test_core_defaults_warp_cuda_output_to_cubin_and_respects_user_override() -> None:
  """Importing `raywarp.core` sets `wp.config.cuda_output = 'cubin'` when unset, while preserving
  any explicit caller override (`'ptx'`)."""
  assert wp.config.cuda_output == "cubin"
  override_code = (
    "import warp as wp\nwp.config.cuda_output = 'ptx'\nimport raywarp.core\nassert wp.config.cuda_output == 'ptx'\n"
  )
  subprocess.run([sys.executable, "-c", override_code], cwd=REPO, check=True)
