"""The listing of every program raywarp compiles (`core/build/programs.py`)."""

from __future__ import annotations

import ast
from pathlib import Path

import pytest
import warp as wp

import raywarp
from raywarp import _warp_compat
from raywarp.core.build import programs
from raywarp.core.trace.optix.device.thin_fast_rich_programs import RICH_RAYGENS, RichPrograms


def test_every_kernel_of_raywarp_is_listed() -> None:
  listed = set(programs.warp_modules())
  missing = [
    name
    for name, module in _warp_compat.user_modules().items()
    if module not in listed and any(k.func.__module__.startswith("raywarp.") for k in module.kernels.values())
  ]
  assert not missing


def test_every_function_that_builds_a_kernel_says_so() -> None:
  """The listing knows a factory by its return type: one without it would compile on first use."""

  def is_kernel(node: ast.AST) -> bool:
    return isinstance(node, ast.FunctionDef) and any("wp.kernel" in ast.unparse(d) for d in node.decorator_list)

  silent = [
    f"{path.name}: {node.name}"
    for path in Path(raywarp.__file__).parent.rglob("*.py")
    for node in ast.walk(ast.parse(path.read_text()))
    if isinstance(node, ast.FunctionDef)
    and any(is_kernel(inner) for inner in ast.walk(node) if inner is not node)
    and (node.returns is None or ast.unparse(node.returns) != "wp.Kernel")
  ]
  assert not silent


def test_every_variant_of_an_optix_program_is_listed() -> None:
  listed = programs.optix_programs()
  assert len(listed) == len(set(listed))
  assert RichPrograms(RICH_RAYGENS[0]) in listed


def test_an_argument_without_a_list_of_values_is_refused() -> None:
  def factory(count: int) -> wp.Kernel: ...

  with pytest.raises(TypeError, match="count"):
    list(programs._calls(factory))  # noqa: SLF001
