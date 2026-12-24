"""Every feature's image matches its reference, on any device and traversal:

pytest tests/golden -n auto                                                  # CPU
pytest tests/golden --golden-device cuda:0 --golden-traversal optix          # RTX
pytest tests/golden --update-golden                                          # accept a change
"""

from __future__ import annotations

from pathlib import Path
from typing import Final

import numpy as np
import pytest
from PIL import Image

from golden.scenes import GOLDEN, render

REFERENCES: Final = Path(__file__).parent / "references"
# Mean difference [of 255 levels] and share of pixels off by over `OUTLIER` (an edge may land on
# either side). The references come from the CPU; a GPU filters textures with 8-bit weights.
MAX_MEAN: Final = {"cpu": 0.5, "cuda": 1.0}
MAX_OUTLIERS: Final = {"cpu": 0.01, "cuda": 0.02}
OUTLIER: Final = 16


@pytest.mark.parametrize("name", GOLDEN)
def test_golden(name: str, request: pytest.FixtureRequest) -> None:
  option = request.config.getoption
  image = render(GOLDEN[name], option("--golden-device"), option("--golden-traversal"))
  reference = REFERENCES / f"{name}.png"
  if option("--update-golden"):
    Image.fromarray(image).save(reference, optimize=True)
    return
  if option("--golden-out"):
    out = Path(option("--golden-out"))
    out.mkdir(parents=True, exist_ok=True)
    Image.fromarray(image).save(out / f"{name}.png")
  difference = np.abs(image.astype(int) - np.asarray(Image.open(reference), int))
  mean, outliers = difference.mean(), (difference.max(axis=2) > OUTLIER).mean()
  kind = option("--golden-device").partition(":")[0]
  assert mean <= MAX_MEAN[kind] and outliers <= MAX_OUTLIERS[kind], (
    f"{name}: mean {mean:.2f}/255, {outliers:.1%} outlier pixels"
  )
