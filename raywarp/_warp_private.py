"""Warp's private parts that several modules of raywarp read, each behind a typed function that
raises when Warp lacks it, and the check that the installed Warp is a supported release.

  - `struct_vars`: `type(struct_instance)._cls.vars`, the ordered field table of a `@wp.struct`.
  - `warp_runtime`: `warp._src.context.runtime`, the `Runtime` with the native library (`.core`)
    and the CUDA toolkit version.

`tests/contracts/test_warp_private.py` lists every private use of Warp in raywarp, the ones made
where they are needed too, and checks them against the installed Warp.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Protocol, cast

import warp as wp
import warp._src.context as _warp_context

from raywarp._warp_versions import WARP_VERSIONS


class StructVar(Protocol):
  """A field descriptor of a `@wp.struct` type (`warp._src.codegen.Var`)."""

  type: object


class WarpRuntime(Protocol):
  """The subset of Warp's private `Runtime` singleton read by raywarp."""

  core: object
  toolkit_version: tuple[int, ...] | None


class _StructClass(Protocol):
  """Private class descriptor attached to a `@wp.struct` instance's class."""

  vars: Mapping[str, StructVar]


def require_compatible() -> None:
  """Raises RuntimeError when the installed Warp is not in `WARP_VERSIONS`. `raywarp.core` calls it
  on import: raywarp reads Warp's private contracts and ships programs compiled for each release."""
  if wp.__version__.split("+")[0] not in WARP_VERSIONS:
    raise RuntimeError(
      f"raywarp runs on warp-lang {', '.join(WARP_VERSIONS)}; found {wp.__version__}. "
      "Install one of them (pip install raywarp picks the newest)."
    )


def struct_vars(struct: object) -> Mapping[str, StructVar]:
  """Field name -> descriptor mapping of a `@wp.struct` instance or its class, in declaration order.

  Warp 1.18 contract: the class of every instance carries `_cls.vars`, mapping each declared field
  name to its `Var` descriptor.

  Raises:
    TypeError: if `struct` is neither.
  """
  cls_meta = getattr(struct, "_cls", None)
  if cls_meta is None or not hasattr(cls_meta, "vars"):
    raise TypeError(f"{struct!r} is not a Warp @wp.struct instance or its class (missing _cls.vars)")
  meta = cast(_StructClass, cls_meta)
  return meta.vars


def warp_runtime(*, init: bool = False) -> WarpRuntime:
  """Returns Warp's initialised `Runtime` singleton (`warp._src.context.runtime`).

  Args:
    init: when True, calls `wp.init()` first if the runtime has not been initialised yet.

  Raises:
    RuntimeError: if Warp has not been initialised (`wp.init()` not yet called).
  """
  if init and getattr(_warp_context, "runtime", None) is None:
    wp.init()
  runtime = getattr(_warp_context, "runtime", None)
  if runtime is None:
    raise RuntimeError("Warp runtime is not initialised; call wp.init() first")
  return cast(WarpRuntime, runtime)
