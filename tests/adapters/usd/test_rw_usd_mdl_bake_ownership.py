"""The MDL CPU bake detaches borrowed SDK tile storage before releasing its handles."""

import ctypes
from types import SimpleNamespace
from typing import cast

import numpy as np
import pytest

pytest.importorskip("pxr")

from raywarp.formats.usd.materials.mdl import bake, sdk


class _Handle:
  def is_valid_interface(self) -> bool:
    return True


class _Canvas(_Handle):
  """An SDK canvas (its own tile): borrowed views do not keep it alive, and its storage is reused
  (here: overwritten) once it is released."""

  def __init__(self, data: bake.Texels) -> None:
    self.data = data

  def get_tile(self) -> SimpleNamespace:
    data = self.data

    def borrow() -> bake.Texels:
      pointer = ctypes.cast(data.ctypes.data, ctypes.POINTER(ctypes.c_uint8 * data.nbytes))
      return np.frombuffer(pointer.contents, dtype=np.float32).reshape(data.shape)

    return SimpleNamespace(is_valid_interface=lambda: True, get_data_numpy=borrow)

  def __del__(self) -> None:
    self.data.fill(np.nan)


class _Baker(_Handle):
  def get_pixel_type(self) -> str:
    return "Float32"

  def bake_texture(self, *_args: object, **_kwargs: object) -> int:
    return 0


@pytest.mark.parametrize("channels", [1, 3])
@pytest.mark.parametrize("side", [1, 2])
def test_bake_owns_texels_after_canvas_release(channels: int, side: int) -> None:
  texels = np.arange(side * side * channels).astype(np.float32).reshape(side, side, channels)
  stored = texels.copy()  # outlives the canvas, to see it overwritten
  images = SimpleNamespace(create_canvas=lambda *_: _Canvas(stored))
  api = cast(sdk.Api, SimpleNamespace(images=images, bake_on_cpu=None))
  result = bake._bake(api, _Baker(), (0.0, 1.0, 0.0, 1.0), side)
  assert result is not None and np.isnan(stored).all()
  np.testing.assert_array_equal(result, texels[::-1])
