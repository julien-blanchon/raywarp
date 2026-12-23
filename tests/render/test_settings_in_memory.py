"""The settings the kernels read from GPU memory (`fields.memory_field`)."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from conftest import caster_scene

import raywarp as rw

_DEVICE = "cuda:0" if wp.is_cuda_available() else "cpu"
# Every stage a memory field belongs to is on: a change of the value switches nothing.
_ON = rw.RenderSettings().replace(
  {
    "aa.mode": "none",
    "gi.enabled": False,
    "lighting.contact_ao": 0.0,
    "exposure.mode": "manual",
    "exposure.ev100": 14.0,
    "grading.kelvin": 6000.0,
    "grading.lut": "warm",
    "atmosphere.start": 1.0,
    "atmosphere.end": 40.0,
    "atmosphere.haze": 0.01,
    "sensor.noise": True,
    "sensor.vignette": (-0.2, 0.0, 0.0),
    "sensor.response": (1.2, 1.0, 0.5, 1.0),
    "sensor.aberration": 0.01,
    "post.dof_aperture": 0.02,
  }
)
_CHANGED: dict[str, object] = {
  "exposure.ev100": 15.0,
  "grading.kelvin": 4000.0,
  "grading.tint": 0.3,
  "grading.lift": (0.05, 0.0, 0.0),
  "grading.gamma": (1.2, 1.0, 1.0),
  "grading.gain": (1.0, 1.3, 1.0),
  "grading.saturation": 0.4,
  "grading.lut": "cool",
  "grading.lut_strength": 0.5,
  "atmosphere.color": (0.9, 0.1, 0.1),
  "atmosphere.start": 0.5,
  "atmosphere.end": 12.0,
  "atmosphere.haze": 0.1,
  "sensor.vignette": (-0.6, 0.0, 0.0),
  "sensor.full_well": 400.0,
  "sensor.read_noise": 30.0,
  "sensor.response": (1.0, 1.4, 0.4, 1.1),
  "sensor.aberration": 0.05,
  "post.dof_aperture": 0.1,
  "post.dof_focus_distance": 0.7,
}


@pytest.fixture(scope="module")
def gpu_scene() -> rw.GpuScene[None]:
  return rw.upload(caster_scene("pane"), device=_DEVICE)


def _renderer(gpu_scene: rw.GpuScene[None], settings: rw.RenderSettings) -> rw.Renderer[None]:
  r = rw.Renderer(gpu_scene, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(24, 24), settings=settings)
  half = np.sin(np.pi / 8)  # tilted down by 45 degrees
  r.camera_pose.assign(np.array([[[0.0, -2.0, 2.0, half, 0.0, 0.0, np.cos(np.pi / 8)]]], np.float32))
  return r


def _image(r: rw.Renderer[None]) -> np.ndarray:
  """A frame whose sensor noise sequence starts over."""
  r.reset_worlds()
  rgb = r.render().rgb
  assert rgb is not None
  return rgb.numpy().view(np.uint8).astype(np.int32)


def test_every_memory_field_has_a_case() -> None:
  assert _CHANGED.keys() == {f.name for f in rw.RenderSettings.fields_table() if f.in_memory}


def test_a_memory_field_keeps_the_graph_and_shows_in_the_next_frame(gpu_scene: rw.GpuScene[None]) -> None:
  with _renderer(gpu_scene, _ON) as r:
    for _ in range(3):  # on CUDA the third frame replays a recorded graph
      before = _image(r)
    version = r.debug.graph_version()
    for name, value in _CHANGED.items():
      r.update_settings({name: value})
      changed = _image(r)
      assert r.debug.graph_version() == version, name
      with _renderer(gpu_scene, _ON.replace({name: value})) as fresh:
        np.testing.assert_array_equal(changed, _image(fresh), err_msg=name)
      assert not np.array_equal(changed, before), name
      r.update_settings({name: _ON.flat()[name]})
      np.testing.assert_array_equal(_image(r), before, err_msg=name)


def test_a_value_that_cannot_be_applied_leaves_the_settings(gpu_scene: rw.GpuScene[None]) -> None:
  with _renderer(gpu_scene, _ON) as r:
    before = _image(r)
    with pytest.raises((ValueError, FileNotFoundError)):
      r.update_settings({"grading.lut": "missing.cube", "grading.saturation": 0.0})
    assert r.settings == _ON
    np.testing.assert_array_equal(_image(r), before)


@pytest.mark.parametrize("off", [{"grading.lut": None}, {"sensor.aberration": 0.0}, {"post.dof_aperture": 0.0}])
def test_a_memory_field_that_turns_a_stage_off_drops_the_graph(gpu_scene: rw.GpuScene[None], off: dict[str, object]) -> None:
  with _renderer(gpu_scene, _ON) as r:
    _image(r)
    version = r.debug.graph_version()
    r.update_settings(off)
    assert r.debug.graph_version() != version
    with _renderer(gpu_scene, _ON.replace(off)) as fresh:
      np.testing.assert_array_equal(_image(r), _image(fresh))
