"""Warp modules of OptiX programs: one raygen each, or all hit programs of a parameter struct.

A builder (`thin_programs.build_thin`, `thin_fast_programs.build_fast`,
`thin_fast_rich_programs.build_rich`) defines all programs of its parameter struct in a
`ProgramModule`, which keeps the selected ones. A raygen compiles alone, so an edit or a new
scene compiles only the raygen it needs, and several raygens compile at the same time.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Final, Protocol, final

import warp as wp

from raywarp.core.kernels.abi.structs import MAX_UNROLL

# Selects the programs every raygen of a parameter struct shares: miss, closest-hit, any-hit and
# intersection.
HIT_PROGRAMS: Final = "hit_programs"
_RAYGEN: Final = "__raygen__"


class ProgramSource(Protocol):
  """What a `ProgramModule` is built from: equal sources define equal programs."""

  @property
  def program(self) -> str:
    """The raygen's name, or `HIT_PROGRAMS`."""
    ...

  def define(self) -> wp.Module:
    """Builds the Warp module."""
    ...


@final
class ProgramModule[Params]:
  """A Warp module holding the OptiX programs selected by `program`.

  Attributes:
    module: the Warp module.
    params: the launch parameters' struct.
  """

  def __init__(self, params: type[Params], program: str) -> None:
    """An empty module for `program` (a raygen's name, or `HIT_PROGRAMS`), whose programs take the
    launch parameters `params`."""
    self.params = params
    self._program = program
    self.module = wp.Module(f"raywarp_optix_{params.__name__}_{program}", None)
    wp.set_module_options(
      {
        "enable_backward": False,
        "default_grid_stride": False,
        "fast_math": True,
        "max_unroll": MAX_UNROLL,
        "strip_hash": True,  # OptiX looks the programs up by name
        "cpu_compiler_flags": "",  # unused, but hashed: Warp's default differs between x86 and ARM
      },
      self.module,
    )

  def _selects(self, name: str) -> bool:
    return name == self._program or (self._program == HIT_PROGRAMS and not name.startswith(_RAYGEN))

  def program(self, name: str) -> Callable[[Callable[[Params], None]], None]:
    """Decorator adding a function of the launch parameters as OptiX program `name`, when this
    module selects it."""

    def add(fn: Callable[[Params], None]) -> None:
      if self._selects(name):
        fn.__annotations__ = {fn.__code__.co_varnames[0]: self.params}  # Warp reads types, not their names
        wp.kernel(fn, module=self.module, name=name, enable_backward=False, entry_point_abi="external_constant_params")

    return add
