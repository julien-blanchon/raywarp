"""The `performance` settings group: which kernel build serves the scene, which ray traversal
backend runs, and when the acceleration structures rebuild; none of it changes the pixels. Pure
launch tuning (BVH builder, micromaps, validation cadence) is not in settings:
`core/pipeline/platform/tuning.py`."""

from __future__ import annotations

import dataclasses
from typing import Literal, final

from raywarp.settings.fields import runtime_field, validate


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class Performance:
  """How the frame is computed; never changes pixels.

  Attributes:
    traversal: "software" (Warp BVH), "optix" (hardware ray tracing) or "auto": OptiX on GPUs
      with RT cores, the software traversal on the CPU and on GPUs without RT cores (A100, H100).
      No fallback: a backend that cannot render the scene raises (OptiX does not trace ropes, dim-1
      deformables: set "software"), as does "auto" on an RT-core GPU without driver OptiX. The
      backend that runs: `Renderer.features.traversal` (C).
    rebuild_every: build the structures that rays are traced against anew every this many frames,
      from the current poses (0: refit only; topology from the first frame's poses): the software
      scene BVH (in place, on the device's schedule: graph-capturable) and the per-world OptiX
      structures (their world cells restarting from the current geometry). Shared scenery is
      static and never rebuilt; a scene without per-world instances rebuilds nothing. Refit only
      degrades as instances travel from where the topology was built: 1000 drifting boxes per
      world, 64 worlds, L4, frames 100-200 -> 1900-2000: OptiX 4.1 -> 12.8 ms refit only vs 3.9 ->
      4.4 ms at 64; software 14.2 -> 97.1 ms vs 9.5 -> 12.1 ms. One rebuild frame costs +3.4 ms on
      a 28 ms frame (an interior of 3784 instances, all per world) and +3.1 ms on 8.5 ms (a room
      of 113; CPU, 2 worlds, 32^2): at 64, 0.2-0.6 % per frame amortised. Hits are the same up to
      float rounding at box and triangle edges (R).
    scene_compile: compile the pixel programs for this one scene, instead of running the
      ready-made versions. Its features and the sizes of its tables are constants. The driver
      compiles them at the first frame, and again when a feature turns on or off or a table
      changes size (seconds each time, announced on stderr). OptiX only: the software traversal
      raises (C).
  """

  traversal: Literal["auto", "software", "optix"] = "auto"
  rebuild_every: int = runtime_field(64, ge=0)
  scene_compile: bool = False

  def __post_init__(self) -> None:
    """Validates the group (ValueError for an invalid value)."""
    validate(self, "performance")
