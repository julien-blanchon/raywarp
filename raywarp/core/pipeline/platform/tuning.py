"""Backend tuning that never changes pixels: measured defaults, not user settings.

The values are read where they are used (micromaps by the OptiX launch, the per-frame validation
cadence by the Renderer). Benchmarks and tests that study
them swap them with `override` (process-global, for the duration of the `with` block: Renderers
built and rendered inside it use the override). The mesh BVH builder is one constant (`MESH_BVH`,
read by the trace backends).
"""

from __future__ import annotations

import contextlib
import dataclasses
from collections.abc import Generator
from typing import Final, Literal, final

from raywarp._base.named import replace_named


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class Tuning:
  """The tuning values.

  Attributes:
    opacity_micromaps: OptiX resolves alpha cut-outs ahead of time with micromaps where their
      alpha test is the same in every world (any-hit calls left on cut-out edges only).
    validate_every: run the per-frame validation (`core/pipeline/worlds/validator.py`) every this
      many eager frames; errors are then reported up to that many frames late (a captured graph
      validates every replay).
    small_workload_software_max_pixels: when > 0 and `performance.traversal="auto"`, routes tiny
      workloads (`nworld * total_pixels <= threshold`) to the single-graph software backend instead
      of OptiX to avoid multi-segment launch overhead (0 disables).
  """

  opacity_micromaps: bool = True
  validate_every: int = 1
  small_workload_software_max_pixels: int = 0

  def __post_init__(self) -> None:
    """Checks the counts (ValueError)."""
    if self.validate_every < 1:
      raise ValueError(f"tuning validate_every must be >= 1, got {self.validate_every}")
    if self.small_workload_software_max_pixels < 0:
      raise ValueError(f"tuning small_workload_software_max_pixels must be >= 0, got {self.small_workload_software_max_pixels}")


# The Warp BVH builder of the mesh BLASes (read at each build: tests swap it).
MESH_BVH: Final[Literal["cubql", "sah", "lbvh"]] = "cubql"

# The tuning stack (`override` pushes, the last one is in effect).
_CURRENT: Final[list[Tuning]] = [Tuning()]


def current() -> Tuning:
  """The tuning in effect."""
  return _CURRENT[-1]


@contextlib.contextmanager
def override(**changes: object) -> Generator[Tuning]:
  """The current tuning with `changes` while the block runs (benchmarks and tests only; one
  thread at a time: the overrides are a process-wide stack).

  Raises:
    TypeError: for an unknown field.
    ValueError: for an invalid value (`Tuning`).
  """
  _CURRENT.append(replace_named(current(), changes))
  try:
    yield _CURRENT[-1]
  finally:
    _CURRENT.pop()
