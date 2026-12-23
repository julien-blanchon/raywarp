"""`PixelCentres`: the geometry outputs of a frame whose rgb rays are shifted by the TAA.

TAA moves every camera ray by up to half a pixel, a new shift each frame, and needs the depth and
motion of those shifted rays. Depth, labels, normals, motion and the other first-hit outputs are
promised at the pixel centre, so when they are requested beside a TAA image one more ray per pixel
finds them. It writes over the shifted values once the display stages have read them. The program
is the one of a render without rgb: no shading, no shadows.
"""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, final

from raywarp.core.outputs.render_outputs import Buffers
from raywarp.settings import Outputs

if TYPE_CHECKING:
  import warp as wp

  from raywarp.core.build.variants.resolve import Resolution
  from raywarp.core.pipeline.frame import Frame
  from raywarp.core.trace.backend import TraceBackend
  from raywarp.core.trace.context import FrameContext
  from raywarp.settings import RenderSettings


def geometry_settings(settings: RenderSettings) -> RenderSettings | None:
  """`settings` with their geometry outputs alone and no TAA; None when the image's own rays
  already go through the pixel centres, or no such output is requested."""
  kinds = settings.centred_outputs()
  if not kinds:
    return None
  outputs = Outputs(**{kind: getattr(settings.outputs, kind) for kind in kinds})
  return settings.replace(outputs=outputs, **{"aa.mode": "none"})


@final
class PixelCentres:
  """The pixel-centre ray of one renderer's geometry outputs."""

  def __init__(self, settings: RenderSettings, resolved: Resolution) -> None:
    """`settings`: `geometry_settings`, `resolved` for the renderer's scene and device."""
    self._settings = settings
    self._resolved = resolved
    self._context: FrameContext | None = None

  def _context_of(self, ctx: FrameContext) -> FrameContext:
    """`ctx` for the geometry outputs alone, writing into its buffers (kept while the renderer's
    structures stay the same)."""
    motion = self._settings.outputs.motion
    history = ctx.history.pixel_centres(status=motion.status) if motion is not None and ctx.history is not None else None
    if self._context is None or self._context.generation != ctx.generation or self._context.history is not history:
      outputs = self._settings.outputs
      found = {name: ctx.buffers.flat_of(name) for name in Buffers.bindable(outputs)}
      arrays = {name: flat[1] for name, flat in found.items() if flat is not None}
      buffers = Buffers(outputs, nworld=ctx.nworld, sizes=ctx.cameras.sizes, device=ctx.scene.device, arrays=arrays)
      r = self._resolved
      self._context = dataclasses.replace(
        ctx,
        settings=self._settings,
        features=r.features,
        effective=r.effective,
        params=r.params,
        relight=None,
        buffers=buffers,
        history=history,
      )
    return self._context

  def run(self, ctx: FrameContext, frame: Frame, seed: wp.array[wp.int32, [1]], backend: TraceBackend) -> None:
    """Writes the pixel-centre values into the outputs of `ctx`."""
    backend.launch_geometry(self._context_of(ctx), frame, seed)
