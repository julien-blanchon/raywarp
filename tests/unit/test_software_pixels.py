"""The software renderer's pixel programs, and two helpers of the frame path."""

from __future__ import annotations

import math
import re
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from raywarp.core.trace.optix import software_pixels
from raywarp.core.trace.optix import wavefront as wf_mod
from raywarp.core.trace.optix.device.thin_fast_rich_programs import RICH_RAYGENS


def test_l2_chunk_cap_never_shatters_worlds() -> None:
  """`_l2_chunk_cap` never splits a single world into uneven chunks on A10G/L4/RTX 6000."""
  mib = 1 << 20
  assert wf_mod._l2_chunk_cap(6 * mib, 80, 108, samples_per_world=512 * 512) is None
  assert wf_mod._l2_chunk_cap(48 * mib, 58, 108, samples_per_world=512 * 512) == int((0.65 * 48 * mib) // 108)
  assert wf_mod._l2_chunk_cap(48 * mib, 58, 108, samples_per_world=1024 * 1024) is None
  assert wf_mod._l2_chunk_cap(96 * mib, 188, 108, samples_per_world=512 * 512) == int((0.65 * 96 * mib) // 108)


def _psnr_u8(a: np.ndarray, b: np.ndarray) -> float:
  diff = a.astype(np.float64) - b.astype(np.float64)
  mse = float(np.mean(diff * diff))
  if mse == 0.0:
    return float("inf")
  return 10.0 * math.log10((255.0 * 255.0) / mse)


def test_fast_srgb_oetf_accuracy_and_psnr() -> None:
  """Fast 3-`sqrt` minimax `color.srgb_oetf_fast8` matches exact IEC 61966-2-1 `color.srgb_oetf`
  within `< 0.15/255` LSB max error and `PSNR >= 60 dB` across `[0, 1]` on CPU Warp."""
  from raywarp.core.post.grading import color as grading_color

  @wp.kernel(enable_backward=False)
  def _eval_srgb(xs: wp.array1d[wp.float32], exact_out: wp.array1d[wp.float32], fast_out: wp.array1d[wp.float32]):
    i = wp.tid()
    x = xs[i]
    exact_out[i] = grading_color.srgb_oetf(x)
    fast_out[i] = grading_color.srgb_oetf_fast8(x)

  n = 65536
  xs_np = np.linspace(0.0, 1.0, n, dtype=np.float32)
  xs = wp.array(xs_np, dtype=wp.float32, device="cpu")
  exact_out = wp.zeros(n, dtype=wp.float32, device="cpu")
  fast_out = wp.zeros(n, dtype=wp.float32, device="cpu")
  wp.launch(_eval_srgb, dim=n, inputs=[xs], outputs=[exact_out, fast_out], device="cpu")

  ex = exact_out.numpy()
  fa = fast_out.numpy()
  max_err_lsb = float(np.max(np.abs(ex - fa))) * 255.0
  assert max_err_lsb < 0.15, f"max_err={max_err_lsb:.4f}/255 LSB >= 0.15"
  u8_ex = np.floor(ex * 255.0 + 0.5).astype(np.uint8)
  u8_fa = np.floor(fa * 255.0 + 0.5).astype(np.uint8)
  psnr = _psnr_u8(u8_ex, u8_fa)
  assert psnr >= 60.0, f"fast srgb_oetf PSNR={psnr:.2f} dB < 60 dB"


@pytest.mark.slow  # one compile of a whole pixel program, up to 80 s
@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA")
@pytest.mark.parametrize("program", RICH_RAYGENS)
def test_pixel_kernels_read_global_memory(program: str, tmp_path: Path) -> None:
  """The compiler knows that the arrays of the launch parameters are in global memory.

  It loses this for every array of a kernel at once, and reads get slow: a `continue` after a
  test that reads a table was enough."""
  wp.compile_aot_module(software_pixels.pixel_module(program, cutouts=True), arch=89, module_dir=tmp_path, use_ptx=True)
  (ptx,) = tmp_path.rglob("*.ptx")
  text = ptx.read_text(errors="replace")
  known = len(re.findall(r"\bld\.global", text))
  unknown = len(re.findall(r"\bld\.(?:v\d\.)?[bfsu]\d+", text))
  assert known > 5 * unknown, f"{known} reads of global memory, {unknown} of unknown memory"
