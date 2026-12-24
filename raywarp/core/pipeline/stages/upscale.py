"""`Upscale`: the smaller cameras and images the trace uses while `aa.scale < 1`. TAA brings their
image to the outputs' size (`core/post/aa/taa.py`)."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, final

from raywarp.core.outputs.render_outputs import Buffers
from raywarp.settings.outputs import internal_sqrt_hdr

if TYPE_CHECKING:
  from raywarp.core.pipeline.cameras import CameraRig
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene
  from raywarp.settings import Outputs, RenderSettings


def _traced(settings: RenderSettings, written: Outputs) -> Outputs:
  """`written` without the display color, which the display writes; the alpha output needs the
  traced coverage and keeps it. A requested "hdr" output is TAA's result, not the traced image."""
  written = dataclasses.replace(written, hdr=internal_sqrt_hdr())
  rgb = settings.outputs.rgb
  if settings.deferred_display() and (rgb is None or not rgb.alpha):
    return dataclasses.replace(written, rgb=None, luminance=None)
  return written


@final
class Upscale:
  """The smaller cameras and images the trace uses.

  Attributes:
    scale: the traced resolution as a fraction of the outputs'.
    rig: the cameras at the traced resolution (poses and thread order: the full-size rig's arrays).
    buffers: the traced images.
  """

  def __init__(self, scene: GpuScene, full: CameraRig, settings: RenderSettings, written: Outputs, *, nworld: int) -> None:
    """The smaller copy of cameras `full` under `settings`, whose trace writes `written`.

    Raises:
      ValueError: for ray-bundle cameras (their rays are given per output pixel).
    """
    self.scale = settings.aa.scale
    self.rig = full.scaled(scene, self.scale)
    self.rig.set_outputs(settings.outputs, depth_with_rgb=settings.depth_with_rgb())
    self._nworld = nworld
    self._traced = _traced(settings, written)
    self.buffers = self._new_buffers()

  def configure(self, settings: RenderSettings, written: Outputs) -> None:
    """Takes settings of the same `scale`, under which the trace writes `written`."""
    self.rig.set_outputs(settings.outputs, depth_with_rgb=settings.depth_with_rgb())
    traced = _traced(settings, written)
    if traced != self._traced:
      self._traced = traced
      self.buffers = self._new_buffers()

  def _new_buffers(self) -> Buffers:
    """The buffers of the traced images."""
    kinds = self._traced
    return Buffers(kinds, nworld=self._nworld, sizes=self.rig.sizes, device=self.rig.device, skip_rgb=kinds.rgb is None)
