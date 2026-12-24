"""The Warp releases raywarp runs on: the one list, read by the version check
(`_warp_private.require_compatible`), the release workflow (one set of compiled OptiX programs for
each) and the test that keeps pyproject.toml's requirement equal to it. It imports nothing, so
that the workflow reads it without Warp.

To add a release: run `tests/contracts/` with it installed, then add it here and in pyproject.toml.
"""

from typing import Final

# 1.19 is left out: its float32 texture sampling is 36-46 % slower on sm_120 (warp#2258).
WARP_VERSIONS: Final[tuple[str, ...]] = ("1.18.0", "1.20.0", "1.20.1")
