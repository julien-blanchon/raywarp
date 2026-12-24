"""Panels that share an image are each fitted with their own reading of it."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from fixtures.poses import at

import raywarp as rw
from raywarp.scene.lighting import emissive
from raywarp.scene.model.report import LoadReport

# (color space, channel) of each panel's reading of the one image.
_READINGS = [("g22_rec709", -1), ("g22_rec709", 0), ("g22_rec709", 1), ("linear", -1)]


def _panels(readings: list[tuple[str, int]]) -> rw.Scene:
  """A square panel for each reading."""
  b = rw.SceneBuilder()
  pixels = np.broadcast_to(np.array([192, 128, 64, 255], np.uint8), (16, 16, 4)).copy()
  image = b.add_image(pixels)
  textures = {space: b.add_texture(image, colorspace=space) for space in dict.fromkeys(s for s, _ in readings)}
  square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)
  mesh = b.add_mesh(np.c_[square, np.zeros(4, np.float32)], np.array([[0, 1, 2], [0, 2, 3]], np.int32), uvs=square)
  for space, channel in readings:
    emission = (rw.scene.Slot.EMISSION_COLOR, rw.scene.TextureRef(textures[space], channel=channel))
    b.add_instance(
      "mesh",
      mesh=mesh,
      material=b.add_material(rw.Material(emission_luminance=100.0, textures=(emission,))),
      xform=at((0, 0, 2)),
    )
  return b.build()


def test_panels_sharing_an_image_are_lit_by_their_own_reading(monkeypatch: pytest.MonkeyPatch) -> None:
  """Panels prepared together get the lights they get alone; an edited image is read again."""
  monkeypatch.setenv("RAYWARP_CACHE_DIR", "")  # the disk cache of fits would hide the reuse in memory
  host = _panels(_READINGS)
  together = emissive.add_panel_lights(host)
  alone = [emissive.add_panel_lights(_panels([reading])).lights for reading in _READINGS]
  for name, values in together.lights.arrays().items():
    if name == "instance" or "." in name:  # the panel's id; tables of all lights (paths, IES)
      continue
    np.testing.assert_array_equal(values, np.concatenate([lights.arrays()[name] for lights in alone]), err_msg=name)
  assert len(np.unique(together.lights.color, axis=0)) == len(_READINGS)
  assert together.report.approximated["emissive_light.texture.colorspace:g22_rec709_scene(converted to Rec.709)"] == 3
  images = dataclasses.replace(host.images, data=np.full_like(host.images.data, 255))
  changed = emissive.add_panel_lights(dataclasses.replace(host, images=images, report=LoadReport()))
  assert not np.array_equal(together.lights.color, changed.lights.color)
