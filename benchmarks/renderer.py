"""A benchmarked renderer: a file `benchmarks/renderers/<name>.py` with its `MODES` ({mode: what it
draws}) and `load(job)`. A `# /// script` header names its packages; they live in an environment of
their own, so nothing here imports the file."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

FOLDER = Path(__file__).parent / "renderers"


def names() -> list[str]:
  """Every renderer file."""
  return sorted(p.stem for p in FOLDER.glob("*.py"))


def modes(name: str) -> list[str]:
  """The keys of `MODES` of renderer `name`, read from its source."""
  for node in ast.parse((FOLDER / f"{name}.py").read_text()).body:
    if isinstance(node, ast.Assign) and ast.unparse(node.targets[0]) == "MODES" and isinstance(node.value, ast.Dict):
      return [ast.literal_eval(key) for key in node.value.keys if key]
  raise ValueError(f"{name}.py has no MODES")


def start(script: Path) -> list[str]:
  """The command that starts `script`: in the environment its header asks for, else in this one."""
  own = script.read_text().startswith("# /// script")
  return [*(["uv", "run", "--quiet", "--script"] if own else [sys.executable]), str(script)]
