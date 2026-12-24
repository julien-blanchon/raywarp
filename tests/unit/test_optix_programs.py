"""OptiX programs on the host: parameter size, flags, generated code, nothing compiled early."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp
from conftest import NO_GI
from fixtures.optix_codegen import cuda_source
from fixtures.poses import at, look_at

import raywarp as rw
from raywarp.core.kernels import wf_common
from raywarp.core.kernels.abi import toggles
from raywarp.core.pipeline import warmup as pipeline_warmup
from raywarp.core.trace.optix import ptx, thin_optix
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs
from raywarp.scene import Light
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model import ies as ies_io
from raywarp.scene.model.lights import LightKind, Shaping
from raywarp.scene.model.material import Material
from raywarp.scene.model.scene import Camera
from raywarp.scene.model.types import InstanceKind

CPU = wp.get_device("cpu")


def _scene_with_lights(nlight: int) -> rw.Scene:
  b = SceneBuilder()
  m_floor = b.add_material(Material(base_color=(0.6, 0.6, 0.6), specular_roughness=0.7))
  b.add_instance(InstanceKind.PLANE, xform=at((0.0, 0.0, 0.0)), size=(5.0, 5.0, 0.1), material=m_floor)
  b.add_instance(InstanceKind.SPHERE, xform=at((0.0, 0.0, 0.5)), size=(0.4, 0.4, 0.4), material=m_floor)
  for k in range(nlight):
    b.add_light(Light.point((float(k) * 0.5 - 1.0, -1.0, 2.5), intensity=20.0))
  b.add_camera("main", Camera(xform=look_at((0.0, -3.0, 1.5), (0.0, 0.0, 0.5)), focal_length=24.0))
  return b.build()


IES_DIR = Path(__file__).resolve().parents[1] / "data" / "scenes" / "ies"


def _ies_hall_scene(n_x: int, n_y: int) -> rw.scene.Scene:
  down_txt = ies_io.read(str(IES_DIR / "downlight_1995.ies"))
  b = SceneBuilder()
  floor = b.add_material(Material(base_color=(0.75, 0.72, 0.68), specular_roughness=0.80))
  b.add_instance(InstanceKind.BOX, xform=at((0.0, 0.0, -0.1)), size=(24.0, 16.0, 0.1), material=floor)
  xs = np.linspace(-16.0, 16.0, n_x)
  ys = np.linspace(-10.0, 10.0, n_y)
  for x in xs:
    for y in ys:
      b.add_light(
        Light(
          kind=LightKind.SPHERE,
          intensity=400.0,
          radius=0.05,
          color=(1.0, 0.94, 0.85),
          shadow_enable=True,
          xform=at((float(x), float(y), 3.0)),
          shaping=Shaping(cone_angle=180.0, ies=down_txt, ies_normalize=True),
        )
      )
  b.add_camera("main", Camera(xform=look_at((0.0, -8.0, 2.0), (0.0, 0.0, 0.0)), focal_length=24.0))
  return b.build()


REPO = Path(__file__).resolve().parents[2]


def test_the_tinted_shadow_flag_is_no_toggle() -> None:
  """The thin rays' flag and the feature toggles share a word."""
  assert (toggles.ALL & toggles.THIN_TINTED_SHADOWS) == 0


def test_optix_trace_flags_bits_are_disjoint() -> None:
  """All `trace_flags` bit masks occupy disjoint bits within signed int32 (`0..30`) per launch
  pipeline (`Fast`: `THIN_*` + `FAST_*`; `Rich`: `THIN_*` without Wavefront-only
  `THIN_DIRECT_SHADOW` + shared `FAST_*` + `RICH_*`)."""
  non_flags = {
    "FAST_SHADOW_BUDGET_MAX",
    "RICH_LIGHT_CAP_MAX",
    "RICH_CAM_OPENCV",
    "RICH_CAM_FTHETA",
  }

  def _collect(mod: object, prefix: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for name in dir(mod):
      if not name.startswith(prefix) or name in non_flags:
        continue
      val = getattr(mod, name)
      if isinstance(val, int) and val > 0 and (val & (val - 1)) == 0:
        out[name] = val
    return out

  thin = _collect(wf_common, "THIN_")
  fast = _collect(thin_fast_programs, "FAST_")
  rich = _collect(thin_fast_rich_programs, "RICH_")
  assert rich.pop("RICH_CENTRED_FIRST") == thin["THIN_CENTRED_FIRST"]

  def _check_disjoint(label: str, group: dict[str, int]) -> None:
    seen: dict[int, str] = {}
    for name, bit in group.items():
      assert bit <= (1 << 30), f"{label}: {name} exceeds signed int32 bit 30"
      assert bit not in seen, (
        f"{label} trace_flags bit collision: {name} collides with {seen[bit]} (bit {bit.bit_length() - 1})"
      )
      seen[bit] = name

  _check_disjoint("Fast", {**thin, **fast})
  # Wavefront-only bits (`THIN_DIRECT_SHADOW`, `THIN_BAKE_MASK`,
  # `THIN_LIGHT_LINKING`) are never passed to `RichLaunchParams` and are reused by
  # `RICH_VISIBLE_LIGHTS` / `RICH_RAY_DOF` / `RICH_COATED`.
  rich_thin = {k: v for k, v in thin.items() if k not in ("THIN_DIRECT_SHADOW", "THIN_BAKE_MASK", "THIN_LIGHT_LINKING")}
  rich_fast = {k: v for k, v in fast.items() if k != "FAST_ALPHA_BLEND"}
  rich_f = {k: v for k, v in rich.items() if k.startswith("RICH_F_")}
  rich_trace = {k: v for k, v in rich.items() if not k.startswith("RICH_F_")}
  _check_disjoint("Rich", {**rich_thin, **rich_fast, **rich_trace})
  _check_disjoint("RichFlags", rich_f)

  assert "RICH_SOFT_SHADOWS" in rich
  assert "RICH_ROLLING_SHUTTER" in rich
  assert "FAST_UNIFORM_MULTICAM" in fast
  assert "FAST_FLEX" in fast
  assert "FAST_ALPHA_BLEND" in fast


def test_a_new_optix_tracer_compiles_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
  """The programs compile when a frame needs them, not in the constructor."""
  compiled: list[wp.Module] = []

  def record(module: wp.Module) -> bytes:
    compiled.append(module)
    return b""

  monkeypatch.setattr(ptx, "compile_ptx", record)
  thin_optix.OptixThinTracer(SimpleNamespace(), wp.get_device(CPU))  # type: ignore[arg-type]
  assert compiled == []


def test_pipeline_warmup_includes_decals() -> None:
  sc = _scene_with_lights(1)
  gpu = rw.upload(sc, device="cpu")

  # Decals (when hdr + position + normal are enabled)
  r_dec = rw.Renderer(
    gpu,
    nworld=1,
    resolution=(16, 16),
    settings=rw.RenderSettings()
    .replace(rw.FAST)
    .replace(
      gi=NO_GI,
      outputs=rw.Outputs.of("rgb", "hdr", "position", "normal"),
    ),
  )
  try:
    names = {k.key for k in pipeline_warmup._post_kernels(r_dec.context())}
    assert any("decal" in n for n in names)
  finally:
    r_dec.close()


def test_fast_programs_generate_cuda_code() -> None:
  """`make_sample_maps` reads no `Materials` field that `FastCoatMaterials` lacks."""
  for program in thin_fast_programs.FAST_RAYGENS:
    assert program in cuda_source(thin_fast_programs.build_fast(program))


def test_core_defaults_warp_cuda_output_to_cubin_and_respects_user_override() -> None:
  """Importing `raywarp.core` sets `wp.config.cuda_output = 'cubin'` when unset, while preserving
  any explicit caller override (`'ptx'`)."""
  assert wp.config.cuda_output == "cubin"
  override_code = (
    "import warp as wp\nwp.config.cuda_output = 'ptx'\nimport raywarp.core\nassert wp.config.cuda_output == 'ptx'\n"
  )
  subprocess.run([sys.executable, "-c", override_code], cwd=REPO, check=True)
