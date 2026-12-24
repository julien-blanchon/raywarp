"""`MipTexture2D`: the levels it takes and refuses."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Final, cast

import numpy as np
import pytest
import warp as wp

from raywarp.core.pipeline.textures.mip_texture import MipTexture2D

ADDRESS: Final = (wp.TextureAddressMode.WRAP, wp.TextureAddressMode.CLAMP)


def test_levels_of_another_size_raise() -> None:
  cpu = wp.get_device("cpu")
  texels = [np.zeros((4, 4, 1), np.float32), np.zeros((2, 2, 1), np.float32)]
  with pytest.raises(ValueError, match="do not match"):
    MipTexture2D([texels[0]] * 2, address=ADDRESS, device=cpu)
  with pytest.raises(ValueError, match="mip level 1 takes"):
    MipTexture2D(texels, address=ADDRESS, device=cpu).write_level(1, texels[0])
  gpu = cast("wp.Device", SimpleNamespace(is_cuda=True))  # the size is checked before any CUDA call
  with pytest.raises(ValueError, match="multiples of 4"):
    MipTexture2D([np.zeros(32, np.uint8)], address=ADDRESS, device=gpu, compression="bc7", size=(6, 4))


def test_a_cpu_texture_takes_the_given_levels() -> None:
  levels = [np.full((h, w, 4), i, np.float32) for i, (h, w) in enumerate(((4, 8), (2, 4), (1, 2), (1, 1)))]
  cpu = wp.get_device("cpu")
  tex = MipTexture2D(levels, address=ADDRESS, device=cpu)
  tex.write_level(2, np.full((1, 2, 4), 7.0, np.float32))
  got = [
    wp.array(ptr=p, shape=lv.shape, dtype=float, device=cpu).numpy() for p, lv in zip(tex._mip_host_ptrs, levels, strict=True)
  ]
  assert [float(a.max()) for a in got] == [0.0, 1.0, 7.0, 3.0]
  with pytest.raises(ValueError, match="need a CUDA device"):
    MipTexture2D([levels[3]], address=ADDRESS, device=cpu, srgb8=True)
