"""The list of the pixel programs' versions is what its tool writes, and nothing else."""

from __future__ import annotations

from raywarp.core.trace.optix.pixel_versions import FEATURES
from tools.release import pixel_versions


def test_the_list_is_what_the_tool_writes() -> None:
  """Change `tools/release/pixel_mixes.txt` or the tool, then run it."""
  assert pixel_versions.SETS.read_text() == pixel_versions.text()


def test_the_tool_knows_every_feature() -> None:
  assert pixel_versions.COST.keys() == FEATURES.keys()
  assert pixel_versions.SHADOW_COST.keys() <= FEATURES.keys()
  assert all(mix <= FEATURES.keys() for mix in pixel_versions.mixes())
