"""The exact lights of a capped scene are the ones that send the most light to the eye: a lamp seen
mirrored in a glossy floor keeps its highlight when others light the floor more (CPU)."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import DOWN, render_host, required

import raywarp as rw
from raywarp.scene.model.types import LightKind

RES = 64
FOVY = 20.0


def _highlight(settings: dict[str, object]) -> float:
  """Peak radiance of a glossy floor 4 m below the camera: a lamp above mirrors in view, and four
  stronger ones aside light the floor more but mirror out of view."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.3, 0.3, 0.3), specular_roughness=0.25))
  b.add_instance("plane", size=(20, 20, 0), xform=np.c_[np.eye(3), [0, 0, -4]], material=floor)
  b.add_light(rw.Light(kind=LightKind.SPHERE, intensity=20.0, radius=0.1, xform=np.c_[np.eye(3), [0.4, 0.0, -1.0]]))
  for x, y in ((3.0, 0.0), (-3.0, 0.0), (0.0, 3.0), (0.0, -3.0)):
    b.add_light(rw.Light(kind=LightKind.SPHERE, intensity=80.0, radius=0.1, xform=np.c_[np.eye(3), [x, y, -2.5]]))
  s = {"lighting.visible_lights": False, "reflections.enabled": False, **settings}
  r = render_host(b.build(), (0.0, 0.0, 0.0), DOWN, fovy=FOVY, res=RES, settings=s)
  return float(required(r.outputs.hdr).numpy().max())


def test_a_mirrored_lamp_is_shaded_exactly() -> None:
  every = _highlight({"lighting.max_exact": None})
  capped = _highlight({"lighting.max_exact": 2})
  assert capped == pytest.approx(every, rel=0.05)
