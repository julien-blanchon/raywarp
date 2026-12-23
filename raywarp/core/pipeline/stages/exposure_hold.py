"""`ExposureHold`: what a renderer's frames leave out while every view keeps the exposure it metered
(`exposure.adaptation="locked"`)."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal, final

if TYPE_CHECKING:
  from raywarp.core.post.exposure.auto import AutoExposure

# What a frame leaves out:
#   "nothing": it meters every view (the kernel itself keeps a locked view's exposure).
#   "metering": the metering launches.
#   "display": the metering and the deferred display: the trace writes the display color.
type LeftOut = Literal["nothing", "metering", "display"]

# Resets after which the views are metered every frame for good: leaving work out changes the
# frame's graph, and a loop that resets its worlds again and again would record it each time.
MAX_RESETS: Final = 2


@final
class ExposureHold:
  """The host's knowledge that every view has its exposure. It changes no image: the metering
  kernel keeps a locked view's exposure too, at the cost of its launches.

  Attributes:
    left_out: what the next frame leaves out.
  """

  def __init__(self) -> None:
    """Nothing is left out."""
    self.left_out: LeftOut = "nothing"
    self._generation = -1  # `AutoExposure.generation` when the hold started
    self._resets = 0

  @property
  def allowed(self) -> bool:
    """Whether a frame may start leaving work out."""
    return self._resets < MAX_RESETS

  def forbid(self) -> None:
    """Every later frame meters: a graph is captured, its replays reset worlds on the device."""
    self._resets = MAX_RESETS

  def start(self, left_out: LeftOut, auto: AutoExposure) -> None:
    """The next frames leave `left_out` out: `auto` has metered every view."""
    self.left_out = left_out
    self._generation = auto.generation

  def outdated(self, auto: AutoExposure | None) -> bool:
    """Whether the metering state was reset since `start`."""
    return self.left_out != "nothing" and (auto is None or auto.generation != self._generation)

  def count_reset(self, *, some_worlds: bool) -> None:
    """Counts a reset of a held exposure (`some_worlds`: not of every world, as an episode loop
    does: it comes again)."""
    self._resets = MAX_RESETS if some_worlds else self._resets + 1
