"""PTX of the OptiX programs (`core/trace/optix/ptx.py`): what its cache key depends on, and that a
program compiles once. NVRTC is stubbed: no GPU needed."""

from __future__ import annotations

import dataclasses
import lzma
import os
import subprocess
import sys
from pathlib import Path

import pytest
import warp as wp

from raywarp.core.trace.optix import ptx
from raywarp.core.trace.optix.device import intrinsics
from raywarp.core.trace.optix.device.program_module import HIT_PROGRAMS, ProgramModule
from raywarp.core.trace.optix.device.thin_fast_programs import FAST_PBR_NOTEX, FAST_PBR_TEX, FastPrograms


@wp.struct
class _Params:
  value: int


@dataclasses.dataclass(frozen=True)
class _Source:
  """A raygen whose code holds the constant `number`."""

  number: int
  program: str = "__raygen__test"

  def define(self) -> wp.Module:
    programs = ProgramModule(_Params, self.program)
    number = self.number

    @programs.program("__raygen__test")
    def raygen(p: _Params) -> None:
      print(p.value + wp.static(number))

    @programs.program("__miss__test")
    def miss(p: _Params) -> None:
      print(p.value)

    return programs.module


@pytest.fixture
def compiled(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> list[str]:
  """The modules NVRTC compiled, with an empty cache and none prepared in this process."""
  names: list[str] = []

  def compile_module(module: wp.Module) -> bytes:
    names.append(module.name)
    return b"// ptx"

  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path))
  monkeypatch.setattr(ptx, "SHIPPED", tmp_path / "shipped")
  monkeypatch.setattr(ptx, "_PTX", {})
  monkeypatch.setattr(ptx, "compile_ptx", compile_module)
  return names


def _restart(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(ptx, "_PTX", {})


def test_a_program_compiles_once_and_again_only_when_its_code_changes(
  compiled: list[str], monkeypatch: pytest.MonkeyPatch
) -> None:
  assert ptx.start(_Source(1)) is ptx.start(_Source(1))
  assert ptx.get(_Source(1)) == b"// ptx" and len(compiled) == 1
  _restart(monkeypatch)
  assert ptx.get(_Source(1)) == b"// ptx" and len(compiled) == 1  # read from the cache
  ptx.get(_Source(2))
  assert len(compiled) == 2


def test_a_shipped_program_does_not_compile(compiled: list[str]) -> None:
  name = ptx.key(_Source(4).define())
  ptx.shipped_file(name).parent.mkdir(parents=True)
  ptx.shipped_file(name).write_bytes(lzma.compress(b"// shipped"))
  assert ptx.get(_Source(4)) == b"// shipped" and not compiled


def test_a_failed_compile_raises_and_is_tried_again(compiled: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
  working = ptx.compile_ptx

  def fail(_module: wp.Module) -> bytes:
    raise RuntimeError("no NVRTC")

  monkeypatch.setattr(ptx, "compile_ptx", fail)
  with pytest.raises(RuntimeError, match="no NVRTC"):
    ptx.get(_Source(3))
  monkeypatch.setattr(ptx, "compile_ptx", working)
  assert ptx.get(_Source(3)) == b"// ptx" and len(compiled) == 1


# Lines of `__raygen__fast_glass`, whose registers `one` and `zero` NVRTC numbers either way.
_GLASS = """\
{{
	.reg .pred 	%p<5677>;
	.reg .f32 	%f<53111>;
	.reg .b64 	%rd<3475>;

$L__BB0_3583:
	setp.eq.s16 	%p4652, %rs1423, 0;
	mov.f32 	%f{one}, 0f3F800000;
	@%p4652 bra 	$L__BB0_3648;

	mov.f32 	%f{zero}, 0f00000000;
	mov.f32 	%f{result}, %f{one};
	ld.global.v2.u8 	{{%rs1424, %rs1425}}, [%rd871+8];
	mov.f32 	%f{result}, %f{zero};
	call (%r1998), _optix_get_payload_0, ();
	mov.b32 	%r1999, %envreg3;
}}
"""
_GLASS_RENUMBERED = """\
{
	.reg .pred 	%p<5677>;
	.reg .f32 	%f<53111>;
	.reg .b64 	%rd<3475>;

$L__BB0_3583:
	setp.eq.s16 	%p1, %rs1, 0;
	mov.f32 	%f1, 0f3F800000;
	@%p1 bra 	$L__BB0_3648;

	mov.f32 	%f2, 0f00000000;
	mov.f32 	%f3, %f1;
	ld.global.v2.u8 	{%rs2, %rs3}, [%rd1+8];
	mov.f32 	%f3, %f2;
	call (%r1), _optix_get_payload_0, ();
	mov.b32 	%r2, %envreg3;
}
"""


@pytest.mark.parametrize(
  ("one", "zero", "result"),
  [(46208, 46209, 51852), (45283, 45284, 50905), (45393, 45394, 50868), (44468, 44469, 49921)],
)
def test_nvrtcs_register_numbers_do_not_change_the_ptx(one: int, zero: int, result: int) -> None:
  """The register pairs found swapped in `fast_glass` and `fast_refl` give one text in both orders,
  each function counts its own registers, and nothing else changes."""
  for first, second in ((one, zero), (zero, one)):
    text = _GLASS.format(one=first, zero=second, result=result)
    assert ptx.renumbered(2 * text.encode()) == 2 * _GLASS_RENUMBERED.encode()


def test_leaving_waits_for_a_running_compile(tmp_path: Path) -> None:
  """A process that ended inside NVRTC crashed in one run of three."""
  script = """
import time
from raywarp.core.trace.optix import ptx
from raywarp.core.trace.optix.device.thin_fast_programs import FAST_PBR_TEX, FastPrograms

def slow(module):
  print("compiling", flush=True)
  time.sleep(1)
  print("compiled", flush=True)
  return b"// ptx"

ptx.compile_ptx = slow
ptx.start(FastPrograms(FAST_PBR_TEX))
"""
  env = {**os.environ, "RAYWARP_CACHE_DIR": str(tmp_path)}
  done = subprocess.run([sys.executable, "-c", script], env=env, capture_output=True, text=True, timeout=120, check=True)
  assert done.stdout.splitlines()[-2:] == ["compiling", "compiled"]


def test_a_module_holds_a_raygen_alone_or_every_hit_program() -> None:
  assert set(_Source(1).define().kernels) == {"__raygen__test"}
  assert set(_Source(1, HIT_PROGRAMS).define().kernels) == {"__miss__test"}


def test_the_key_names_the_code_and_not_the_install_folder_or_the_cpu(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  keys = {ptx.key(FastPrograms(name).define()) for name in (FAST_PBR_NOTEX, FAST_PBR_TEX, HIT_PROGRAMS)}
  assert len(keys) == 3
  monkeypatch.setattr(intrinsics, "INCLUDE_DIR", tmp_path)
  monkeypatch.setattr(wp.config, "cpu_compiler_flags", "-march=armv8-a")  # Warp's default depends on the CPU
  assert ptx.key(FastPrograms(FAST_PBR_TEX).define()) in keys
