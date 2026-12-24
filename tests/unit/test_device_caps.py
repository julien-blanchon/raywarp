"""`DeviceCaps`: the CPU's values, and a GPU's register limits by generation."""

from __future__ import annotations

from raywarp.core.pipeline.platform import device as device_lib
from raywarp.core.pipeline.platform.device import DeviceCaps, device_caps


def _mock_gpu_caps(*, arch: int) -> DeviceCaps:
  return DeviceCaps(
    alias="cuda:0",
    kind="cuda",
    arch=arch,
    rt_cores=device_lib.has_rt_cores(arch),
    graphs=True,
    pinned=True,
    device_textures=True,
    parallel_launch=True,
  )


def test_cpu_device_caps_safe_defaults() -> None:
  """CPU `DeviceCaps` exposes zero hardware attributes."""
  caps = device_caps("cpu")
  assert caps.kind == "cpu"
  assert caps.arch == 0


def test_per_arch_optix_register_caps() -> None:
  """Architecture-specific OptiX register caps (`optix_fast_max_registers` /
  `optix_rich_max_registers`) tune Blackwell RTX (`sm_120`) for 32-warp occupancy (64 uncoated)
  and Ada (`sm_89`) against spills (96 fast, 128 textured rich) while keeping generic defaults."""
  from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs

  t4 = _mock_gpu_caps(arch=75)
  a10g = _mock_gpu_caps(arch=86)
  l4 = _mock_gpu_caps(arch=89)
  rtx6000 = _mock_gpu_caps(arch=120)

  # Core 1-SPP inline fast path (`thin_fast`)
  assert device_caps("cpu").optix_fast_max_registers(coated=False) == 80
  assert t4.optix_fast_max_registers(coated=False) == 80
  assert a10g.optix_fast_max_registers(coated=False) == 80
  assert l4.optix_fast_max_registers(coated=False) == 96
  assert l4.optix_fast_max_registers(coated=True) == 96
  assert rtx6000.optix_fast_max_registers(coated=False) == 64
  assert rtx6000.optix_fast_max_registers(coated=True) == 96
  assert thin_fast_programs.fast_max_registers(coated=False, arch=89) == 96
  assert thin_fast_programs.fast_max_registers(coated=False, arch=120) == 64

  # Lazy rich path (`thin_fast_rich`)
  refl = thin_fast_rich_programs.RICH_REFL
  bounce = thin_fast_rich_programs.RICH_BOUNCE
  glass = thin_fast_rich_programs.RICH_GLASS
  assert l4.optix_rich_max_registers(program=refl, coated=False, textured=False) == 72
  assert l4.optix_rich_max_registers(program=refl, coated=False, textured=True) == 128
  assert l4.optix_rich_max_registers(program=bounce, coated=False, textured=True) == 128
  assert rtx6000.optix_rich_max_registers(program=refl, coated=False, textured=False) == 72
  assert rtx6000.optix_rich_max_registers(program=refl, coated=False, textured=True) == 96
  assert l4.optix_rich_max_registers(program=glass, coated=False, textured=True) == 128
  assert rtx6000.optix_rich_max_registers(program=thin_fast_rich_programs.RICH_SHADOW, coated=True) == 64
  assert rtx6000.optix_rich_max_registers(program=glass, coated=False, textured=True) == 96
  assert thin_fast_rich_programs.rich_max_registers(program=refl, coated=False, arch=89, textured=True) == 128
