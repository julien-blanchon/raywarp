"""What a Warp device can do (CUDA graphs, pinned memory, OptiX, ...) and how CPU launches use
every core: the one place that tells a CPU device from a CUDA one.

Contract: no module tests `device.is_cuda`, `device.arch` or a stream's capture state itself; it
asks `device_caps(device)` what the device can do, by capability (`graphs`, `pinned`,
`device_textures`, ...), not by kind. `DeviceCaps` is a frozen record built once per Warp device
(`functools.cache` on the device alias); only `capturing()` reads live state (the current
stream). A new device kind (e.g. Metal) adds a `kind` and fills the same fields, and the code
that reads them does not change.

The OptiX traversal's device-level requirements (a CUDA device, the driver's OptiX, the bundled SDK
headers) are `DeviceCaps.optix`, probed on first access (it loads the driver's OptiX library); a
scene's own requirements are the trace backend's (`core/trace/backend.py`).

`launch_bands` is the one way to run a launch over all the CPU's cores (a CPU launch runs on one
thread): bands of the launch's range on the process's worker threads
(`_base/threads.py`), one per core of its affinity and shared by every caller. That is the CPU
budget of the bakes: threads of one process share those cores (no oversubscription), and worker
processes get theirs by pinning (`taskset`, `os.sched_setaffinity`).
"""

from __future__ import annotations

import dataclasses
import functools
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Final, Literal, final

import numpy as np
import warp as wp

from raywarp._base import threads
from raywarp.core.pipeline.platform import module_lock

# Guard concurrent Warp module loads and modifications (`module_lock.install`): imported before any
# of raywarp's kernels.
module_lock.install()

# First SM version of the Blackwell RTX GPUs (RTX 50xx, RTX PRO 6000): their register caps differ.
_BLACKWELL_RTX_ARCH: Final = 120
# First SM version with RT cores (Turing), and the later SM versions of GPUs without them: GA100
# (8.0: A100 / A30), Jetson Orin (8.7), GH100 (9.0: H100 / H200 / GH200), GB100 / GB200 (10.0),
# Jetson Thor (10.1 before CUDA 13, 11.0 after; its published spec lists no RT cores) and GB300
# (10.3). CUDA exposes no RT-core attribute: the SM version is the only device-level record of the
# hardware (NVIDIA's architecture specs). An SM version not listed here (a future one) counts as
# having RT cores: OptiX then runs or raises, never a silent choice.
_FIRST_RT_ARCH: Final = 75
_COMPUTE_ONLY_ARCHS: Final = frozenset({80, 87, 90, 100, 101, 103, 110})

# Per-architecture OptiX register-cap profiles (`optix_fast_max_registers` /
# `optix_rich_max_registers`), hardware-measured across 6 GPU architectures:
# - Blackwell RTX (`sm_120`, RTX PRO 6000): 64 regs uncoated unlocks 32 warps/SM (66.7% vs 50.0%
#   at 80) without spilling on Blackwell's uniform register file (+4.95% Franka 512^2x512w FAST).
# - Ada (`sm_89`, L4/L40S): 80 regs spills across `optixTrace` call boundaries on the Ada
#   compiler; 96 regs eliminates spills (+19.11% 4/4 ABBA on Franka 512^2x512w FAST, +15.26% on
#   128^2x512w FAST, pixel-exact), and textured rich shading gains +13.4% at 128 regs.
_ADA_ARCH: Final = 89


def optix_fast_max_registers(arch: int, *, coated: bool) -> int:
  """Architecture-tuned OptiX register cap for the core 1-SPP inline fast-path module (`thin_fast`).

  Args:
    arch: CUDA SM version (e.g. `89` for Ada, `120` for Blackwell RTX, `0` for generic default).
    coated: Whether the active scene has clearcoat materials.
  """
  if arch >= _BLACKWELL_RTX_ARCH:
    return 96 if coated else 64
  if arch == _ADA_ARCH:
    return 96
  return 96 if coated else 80


def optix_rich_max_registers(
  arch: int,
  *,
  program: str,
  coated: bool,
  area_lights: bool = False,
  light_grid: bool = False,
  textured: bool = False,
) -> int:
  """Architecture-tuned OptiX register cap for lazy rich companion modules (`thin_fast_rich`).

  Args:
    arch: CUDA SM version (`0` for generic default).
    program: OptiX raygen entrypoint name (`__raygen__fast_refl`, `__raygen__fast_glass`, etc.).
    coated: Whether clearcoat materials are active.
    area_lights: Whether LTC area lights are active.
    light_grid: Whether the light culling grid is active.
    textured: Whether material textures are active in the scene.
  """
  if program == "__raygen__fast_shadow":
    return 64
  if program == "__raygen__fast_glass_walk":
    return 128
  if program == "__raygen__fast_glass":
    if area_lights or light_grid or coated or (arch == _ADA_ARCH and textured):
      return 128
    return 96
  if program in ("__raygen__fast_refl_bounce", "__raygen__fast_glass_bounce"):
    if area_lights or light_grid or coated or program == "__raygen__fast_glass_bounce":
      return 128
    if arch == _ADA_ARCH and textured:
      return 128
    return 96
  # `__raygen__fast_refl` (Pass 1 primary + direct lighting):
  if area_lights or light_grid:
    return 128
  if arch == _ADA_ARCH and textured:
    return 128
  if arch >= _BLACKWELL_RTX_ARCH and textured:
    return 96
  return 96 if coated else 72


def driver_version() -> str:
  """The running NVIDIA driver's version (e.g. `"580.95.05"`; `""` when unknown)."""
  try:
    text = Path("/proc/driver/nvidia/version").read_text()
  except OSError:
    return ""
  for word in text.split():
    parts = word.split(".")
    if len(parts) >= 2 and all(p.isdigit() for p in parts):
      return word
  return ""


def has_rt_cores(arch: int) -> bool:
  """Whether a CUDA GPU of SM version `arch` (e.g. 89 for 8.9) has ray-tracing (RT) cores; 0 (the
  CPU) has none."""
  return arch >= _FIRST_RT_ARCH and arch not in _COMPUTE_ONLY_ARCHS


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class OptixSupport:
  """Whether this device can run the OptiX traversal at all (before any scene requirement).

  Attributes:
    available: a CUDA device whose driver serves the OptiX ABI of the binding
      (`trace.optix.api.unavailable_reason`), with the bundled OptiX SDK headers of that release.
    reason: why not (None when available), worded to follow "OptiX cannot run: ".
  """

  available: bool
  reason: str | None


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class DeviceCaps:
  """What a Warp device can do, resolved once (`device_caps`). Not slotted: `optix` is a
  `functools.cached_property` (it needs the instance `__dict__`).

  Attributes:
    alias: the Warp device alias ("cpu", "cuda:0", ...).
    kind: "cpu" or "cuda".
    arch: SM version of a CUDA device (e.g. 89, 120); 0 on the CPU.
    rt_cores: a GPU with ray-tracing cores (`has_rt_cores`): `traversal="auto"` traces with OptiX
      there and with the software traversal elsewhere (`trace.backend.select`).
    graphs: CUDA graph capture (`Renderer.capture`, `SensorCamera.capture`).
    pinned: page-locked host memory, so device -> host copies need no synchronisation.
    device_textures: textures are built on the device (sRGB decode and mip chain as kernels,
      device -> CUDA-array copies) and the texture unit decodes 8-bit sRGB color before filtering
      (`TextureStorage` "srgb8"); otherwise textures are built on the host and color is float16.
    parallel_launch: a kernel launch runs on many threads; a CPU launch runs on one, so host-side
      NumPy or launches split in bands on host threads are faster there.
  """

  alias: str
  kind: Literal["cpu", "cuda"]
  arch: int
  rt_cores: bool
  graphs: bool
  pinned: bool
  device_textures: bool
  parallel_launch: bool

  def optix_fast_max_registers(self, *, coated: bool) -> int:
    """Architecture-tuned OptiX register cap for the core 1-SPP inline fast-path module."""
    return optix_fast_max_registers(self.arch if self.kind == "cuda" else 0, coated=coated)

  def optix_rich_max_registers(
    self,
    *,
    program: str,
    coated: bool,
    area_lights: bool = False,
    light_grid: bool = False,
    textured: bool = False,
  ) -> int:
    """Architecture-tuned OptiX register cap for lazy rich companion OptiX modules."""
    return optix_rich_max_registers(
      self.arch if self.kind == "cuda" else 0,
      program=program,
      coated=coated,
      area_lights=area_lights,
      light_grid=light_grid,
      textured=textured,
    )

  @functools.cached_property
  def optix(self) -> OptixSupport:
    """The OptiX traversal's device-level requirements (probed on first access: loads the driver's
    OptiX function table)."""
    if self.kind != "cuda":
      return OptixSupport(available=False, reason="it needs a CUDA device")
    from raywarp.core.trace.optix import api  # noqa: PLC0415  # the OptiX stack: on first probe
    from raywarp.core.trace.optix.device import intrinsics as optix_device

    reason = api.unavailable_reason()
    if reason is not None:
      return OptixSupport(available=False, reason=reason)
    inc = optix_device.include_dir()
    if inc is None:
      return OptixSupport(available=False, reason=f"the bundled OptiX SDK headers are missing ({optix_device.INCLUDE_DIR})")
    reason = optix_device.headers_reason(inc)
    return OptixSupport(available=reason is None, reason=reason)

  def capturing(self) -> bool:
    """Whether the device's current stream is recording a CUDA graph (never on the CPU)."""
    return self.graphs and wp.get_stream(self.alias).is_capturing


def device_caps(device: wp.DeviceLike) -> DeviceCaps:
  """The capabilities of `device` (resolved once per device; None: Warp's default device)."""
  return _resolve(wp.get_device(device).alias)


# Reusable pinned D2H staging bounds for `host_copy` / `pinned_host_copy`:
# Measured on PCIe Gen5 RTX PRO 6000: at 8.3 MB (1080p RGBA8), staging + host memcpy is 0.65x vs
# direct pageable (page-fault + memcpy dominates), while direct `pinned_host_copy(..., out=buf)` is
# 3.24x (52.2 GB/s). At 64 MB, staging beats pageable by 1.41x; direct pinned is 30.93x (56.3 GB/s).
# So `host_copy` stages at >= 16 MiB; callers wanting zero-copy 50+ GB/s at any size pass `out=`.
_PINNED_STAGE_MIN_BYTES: Final = 16 << 20
_PINNED_STAGE_MAX_BYTES: Final = 128 << 20
_PINNED_STAGE_LOCK: Final = threading.Lock()
_PINNED_STAGE_BUF: list[wp.array | None] = [None]


def _get_pinned_stage(nbytes: int) -> wp.array:
  """Returns a reusable page-locked host `uint8` buffer of at least `nbytes` bytes (caller holds
  `_PINNED_STAGE_LOCK`)."""
  buf = _PINNED_STAGE_BUF[0]
  if buf is None or int(buf.shape[0]) < nbytes:
    cap = min(_PINNED_STAGE_MAX_BYTES, max(nbytes, _PINNED_STAGE_MIN_BYTES))
    buf = wp.empty(cap, dtype=wp.uint8, device="cpu", pinned=True)
    _PINNED_STAGE_BUF[0] = buf
  return buf


def host_copy(a: wp.array) -> np.ndarray:
  """`a`'s values on the host, as `a.numpy()` returns them (a CPU array: its alias), without
  touching the device's current stream.

  `array.numpy()` copies a CUDA array on the device's null stream by making it the device's
  current stream for the copy (`wp.ScopedStream`). The current stream is process-wide: two
  threads doing that at once can leave the null stream current for good, and every later launch
  runs there (an OptiX launch then failed). This copy names the null stream instead (`wp.copy`'s
  `stream`): the same order (after the earlier work of the device's blocking streams). For large
  contiguous CUDA arrays (`>= 256 KiB`), stages through a reusable page-locked (pinned) host
  buffer so PCIe DMA runs at full pinned bandwidth (~54 GB/s on PCIe Gen5 vs ~1.8 GB/s pageable)
  while still returning a fresh, owned NumPy array.
  """
  device = wp.get_device(a.device)
  if not device.is_cuda or not a.ptr:
    return a.numpy()
  nbytes = int(a.capacity) if a.is_contiguous else 0
  if a.is_contiguous and _PINNED_STAGE_MIN_BYTES <= nbytes <= _PINNED_STAGE_MAX_BYTES and not device_caps(device).capturing():
    return pinned_host_copy(a, copy_out=True)
  out = wp.empty(a.shape, dtype=a.dtype, device="cpu")
  wp.copy(out, a, stream=device.null_stream)
  return out.numpy()


def pinned_host_copy(
  a: wp.array,
  *,
  out: wp.array | None = None,
  stream: wp.Stream | None = None,
  copy_out: bool = False,
) -> np.ndarray:
  """Fast page-locked (pinned) CUDA -> host DMA readback of `a` (up to ~31x faster than pageable
  `host_copy` on PCIe Gen5: ~54 GB/s vs ~1.8 GB/s).

  Args:
    a: Source Warp array (CPU arrays return `a.numpy()` directly).
    out: Optional caller-owned pinned CPU `wp.array` of matching shape and dtype (reused across
      frames for zero-extra-copy full DMA bandwidth). When `None`, stages through a reusable
      process-wide pinned buffer (chunked if `> 128 MiB`) and returns a fresh owned NumPy array.
    stream: CUDA stream to order the D2H copy on (default: `device.null_stream`).
    copy_out: When `out` is provided, return an owned `.copy()` instead of a view into `out`.
  """
  device = wp.get_device(a.device)
  if not device.is_cuda or not a.ptr:
    res = a.numpy()
    return res.copy() if copy_out else res
  s = device.null_stream if stream is None else stream
  if out is not None:
    wp.copy(out, a, stream=s)
    wp.synchronize_stream(s)
    arr = out.numpy()
    return arr.copy() if copy_out else arr
  if not a.is_contiguous:
    tmp = wp.empty(a.shape, dtype=a.dtype, device="cpu", pinned=True)
    wp.copy(tmp, a, stream=s)
    wp.synchronize_stream(s)
    return tmp.numpy().copy()
  nbytes = int(a.capacity)
  if nbytes == 0:
    return wp.empty(a.shape, dtype=a.dtype, device="cpu").numpy()
  # Allocate via Warp CPU array so vectors (`vec3`), matrices (`mat33`), and `@wp.struct` dtypes
  # get their exact NumPy shape/structured dtype and byte size (`result.nbytes == a.capacity`).
  result = wp.empty(a.shape, dtype=a.dtype, device="cpu").numpy()
  if result.nbytes != nbytes or not result.flags["C_CONTIGUOUS"]:
    tmp = wp.empty(a.shape, dtype=a.dtype, device="cpu", pinned=True)
    wp.copy(tmp, a, stream=s)
    wp.synchronize_stream(s)
    return tmp.numpy().copy()
  dst_u8 = result.view(np.uint8).reshape(-1)
  src_u8 = wp.array(ptr=int(a.ptr), dtype=wp.uint8, shape=(nbytes,), device=device, copy=False)
  with _PINNED_STAGE_LOCK:
    chunk = min(nbytes, _PINNED_STAGE_MAX_BYTES)
    stage = _get_pinned_stage(chunk)
    offset = 0
    while offset < nbytes:
      take = min(chunk, nbytes - offset)
      wp.copy(stage[:take], src_u8[offset : offset + take], stream=s)
      wp.synchronize_stream(s)
      dst_u8[offset : offset + take] = stage[:take].numpy()
      offset += take
  return result


def stream_handle(stream: wp.Stream) -> int:
  """The CUDA handle of `stream` for a native call (OptiX, CUDA): 0 for the device's null stream,
  whose Warp handle is None (a thread of the caller's may hold it current: `host_copy`)."""
  return int(stream.cuda_stream or 0)


@functools.cache
def _resolve(alias: str) -> DeviceCaps:
  """Builds the record of the device `alias` (cached: devices do not change in a process)."""
  device = wp.get_device(alias)
  cuda = device.is_cuda
  arch = int(device.arch) if cuda else 0
  return DeviceCaps(
    alias=alias,
    kind="cuda" if cuda else "cpu",
    arch=arch,
    rt_cores=cuda and has_rt_cores(arch),
    graphs=cuda,
    pinned=cuda,
    device_textures=cuda,
    parallel_launch=cuda,
  )


# launch(a, b): the kernels of one band, over [a, b) of the launch's range.
type BandLaunch = Callable[[int, int], None]


def launch_bands(
  module: wp.Module, *, device: wp.DeviceLike, n: int, launch: BandLaunch, min_band: int, per_core: int = 1
) -> None:
  """Runs `launch(a, b)` (kernels of `module` launched on `device` over [a, b) of a range of `n`)
  over [0, n).

  One call where launches run in parallel; on the CPU (one thread per launch) `per_core` bands of
  at least `min_band` per core (more than one balances bands of uneven cost: a core that ends
  first takes the next), run on the worker threads (`_base/threads.py`): a launch releases the
  GIL, and each band writes its own outputs, so the result is that of the single launch.
  Concurrent callers (worker threads) queue their bands on the same threads; a call from a band
  itself runs as one launch. `module` is loaded first (one compile, not one per thread).
  `launch` passes `device=` to its launches: the bands set no default device (Warp's default
  device is process-wide: a `wp.ScopedDevice` per band thread raced, and its last restore could
  leave the caller's process on the CPU device).

  Raises:
    ValueError: for `min_band` or `per_core` < 1.
    Exception: the first failing band's, once every started band ended.
  """
  if min_band < 1:
    raise ValueError(f"launch_bands: min_band must be >= 1, got {min_band}")
  if per_core < 1:
    raise ValueError(f"launch_bands: per_core must be >= 1, got {per_core}")
  dev = wp.get_device(device)
  serial = device_caps(dev).parallel_launch or threads.in_worker() or wp.config.mode == "debug"
  nband = 1 if serial else min(threads.process_cores() * per_core, n // min_band)
  if nband <= 1:
    launch(0, n)
    return
  wp.load_module(module, device=dev)

  threads.parallel_map(lambda k: launch(n * k // nband, n * (k + 1) // nband), range(nband))
