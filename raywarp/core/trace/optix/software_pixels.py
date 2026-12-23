"""The pixel programs as Warp kernels: the same shading as OptiX, on the software traversal."""

from __future__ import annotations

import functools
from collections.abc import Sequence
from typing import TYPE_CHECKING, final

import warp as wp

from raywarp.core.kernels.wf_common import THIN_ALPHA_CUTOUT
from raywarp.core.pipeline.platform.device import device_caps, launch_bands
from raywarp.core.trace import frame_structs
from raywarp.core.trace.optix.device.thin_fast_rich_programs import (
  SOFTWARE_BLOCK,
  RichLaunchParams,
  RichPrograms,
  SoftwareGeometry,
  SoftwareLaunchParams,
  build_rich,
  rich_materials_from,
  software_tracer,
)
from raywarp.core.trace.optix.thin_optix import BoundEntries, CustomGeometry, CutFn, PixelRenderer

if TYPE_CHECKING:
  from raywarp.core.kernels.wf_common import WavefrontGeo
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.shade.materials.material import LayeredMaterials
  from raywarp.core.trace.context import FrameContext


@functools.cache
def pixel_module(program: str, *, cutouts: bool) -> wp.Module:
  """The module of pixel program `program` (one of `RICH_RAYGENS`): one kernel. `cutouts`: for
  scenes with cut-out materials (`software_tracer`)."""
  return build_rich(program, software_tracer(cutouts=cutouts))


def pixel_kernel(program: str, *, cutouts: bool) -> wp.Kernel:
  """The kernel of `pixel_module`."""
  (kernel,) = pixel_module(program, cutouts=cutouts).kernels.values()
  return kernel


def _has_cutouts(params: RichLaunchParams) -> bool:
  """Whether the frame's scene has cut-out materials."""
  return (params.trace_flags & THIN_ALPHA_CUTOUT) != 0


@final
class SoftwarePrograms:
  """Launches the pixel programs as kernels (`PixelPrograms`)."""

  def __init__(self, device: wp.Device) -> None:
    """The kernels on `device`."""
    self._device = device
    self._is_cpu = device_caps(device).kind == "cpu"

  def create_modules(
    self,
    passes: Sequence[tuple[RichPrograms, int]],
    params: RichLaunchParams,
    bound: BoundEntries,
    *,
    prelink_locked_exposure: bool,
  ) -> None:
    """Loads the kernels of `passes`."""
    del bound, prelink_locked_exposure
    for source, _registers in passes:
      pixel_module(source.program, cutouts=_has_cutouts(params)).load(self._device, block_dim=SOFTWARE_BLOCK)

  def launch(
    self,
    source: RichPrograms,
    params: RichLaunchParams,
    count: int,
    cut_fn: CutFn | None = None,
    *,
    max_registers: int,
    bound: BoundEntries,
    prelink_locked_exposure: bool = False,
  ) -> None:
    """Runs the kernel of `source` for `count` threads, in bands over the cores of a CPU."""
    del cut_fn, max_registers, bound, prelink_locked_exposure
    if count <= 0:
      return
    kernel = pixel_kernel(source.program, cutouts=_has_cutouts(params))
    if not self._is_cpu:
      wp.launch(kernel, dim=count, inputs=[params, 0], block_dim=SOFTWARE_BLOCK, device=self._device)
      return

    def band(a: int, b: int) -> None:
      wp.launch(kernel, dim=b - a, inputs=[params, a], device=self._device)

    launch_bands(kernel.module, device=self._device, n=count, launch=band, min_band=2048, per_core=4)


@final
class SoftwarePixels(PixelRenderer):
  """The pixel programs on the software traversal."""

  def __init__(self, device: wp.Device) -> None:
    """A renderer on `device`; kernels load on first use."""
    super().__init__(device)
    self._programs = SoftwarePrograms(device)

  def pixel_programs(self) -> SoftwarePrograms:
    """The kernels."""
    return self._programs

  def custom_geometry(self) -> CustomGeometry:
    """Nothing: the traversal intersects curves and primitives itself."""
    return CustomGeometry(self._dummy_i, self._dummy_i2, self._dummy_i, self._dummy_i2, self._dummy_u32, None)

  def structures(self, ctx: FrameContext) -> tuple[int, ...]:
    """The addresses of the traversal structures."""
    sw = ctx.software
    bvh = sw.bvh
    trees = (int(bvh.bvh_id), int(bvh.shared_bvh_id), int(bvh.deformables.parts.ptr or 0)) if bvh is not None else (0, 0, 0)
    rot = int(sw.rot_trace.ptr or 0) if sw.rot_trace is not None else 0
    return (*trees, rot, int(sw.mesh_bvh_id.ptr or 0))

  def launch_params(self, ctx: FrameContext, frame: Frame, geo: WavefrontGeo, mats: LayeredMaterials) -> RichLaunchParams:
    """Launch parameters over the software traversal's geometry."""
    cut = rich_materials_from(mats)
    out = frame_structs.fill_software(SoftwareGeometry(), ctx, frame, cut=cut)  # pyrefly: ignore[bad-argument-type]
    out.bits, out.bits2, out.rt = geo.bits, geo.bits2, geo.rt
    p = SoftwareLaunchParams()
    p.geo = out
    return p

  def bound_params(self, p: RichLaunchParams) -> BoundEntries:
    """None: kernels read every parameter at run time."""
    del p
    return ()
