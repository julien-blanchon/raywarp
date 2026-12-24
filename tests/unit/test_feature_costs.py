"""`Renderer.profile(features=True)`: what each feature costs, measured beside the renderer."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.pipeline import feature_costs
from raywarp.core.pipeline.feature_costs import SWITCHES, _twin

SIZE = (24, 16)


def _at(x: float, y: float, z: float) -> np.ndarray:
  return np.c_[np.eye(3), [x, y, z]]


def _scene(*, glass: bool, lamps: int) -> rw.Scene:
  """A box, or a pane of glass over it, on a floor under `lamps` lamps."""
  b = rw.SceneBuilder()
  b.add_instance("box", size=(4.0, 4.0, 0.1), xform=_at(0.0, 0.0, -0.1))
  b.add_instance("box", size=(0.4, 0.4, 0.4), xform=_at(0.0, 0.0, 0.4), color=(0.8, 0.2, 0.1, 1.0))
  if glass:
    b.add_instance("box", size=(1.0, 1.0, 0.02), xform=_at(0.0, 0.0, 1.5), color=(0.3, 0.6, 0.9, 0.3))
  for i in range(lamps):
    b.add_light(rw.Light.point((np.cos(i), np.sin(i), 2.5), intensity=20.0))
  b.add_camera("cam", rw.scene.Camera(xform=_at(0.0, 0.0, 4.0)))
  return b.build()


def _renderer(scene: rw.Scene, settings: dict[str, object], *, randomised: bool = False) -> rw.Renderer[None]:
  chosen = rw.RenderSettings().replace(
    {"performance.traversal": "software", "gi.enabled": True, "gi.max_probes": 64, "gi.rays": 32} | settings
  )
  cameras, per_world = ([rw.CameraSpec()], rw.PerWorld(material=["color"])) if randomised else (None, None)
  return rw.Renderer(rw.upload(scene, "cpu"), nworld=2, resolution=SIZE, settings=chosen, cameras=cameras, per_world=per_world)


def _rgb(r: rw.Renderer[None]) -> np.ndarray:
  rgb = r.outputs.rgb
  assert rgb is not None
  return rgb.numpy().copy()


def test_every_switch_changes_settings_that_exist_and_stays_valid() -> None:
  names = [s.feature for s in SWITCHES]
  assert len(set(names)) == len(names)
  for preset in (rw.FAST, rw.BALANCED, rw.QUALITY):
    for switch in SWITCHES:
      if "aa.scale" in switch.changes and preset is rw.FAST:
        continue  # it needs the temporal filter: not offered without it
      rw.RenderSettings().replace(preset).replace(switch.changes).check()


def test_a_switch_resets_the_settings_only_its_feature_reads() -> None:
  """A changed setting of an effect that is off is refused (`settings/render.py` `_NEEDS`): with
  every setting of every such effect changed, each switch still gives settings that fit."""
  settings = rw.RenderSettings().replace(
    {
      "exposure.mode": "auto",
      "exposure.key": 0.3,
      "post.dof_aperture": 0.01,
      "post.dof_focus_distance": 2.0,
      "post.bloom_strength": 0.2,
      "post.bloom_threshold": 3.0,
      "post.bloom_knee": 0.5,
      "sensor.noise": True,
      "sensor.read_noise": 9.0,
      "sensor.depth": "stereo",
      "sensor.baseline": 0.2,
      "sensor.edge_dropout": 0.5,
      "sensor.edge_threshold": 0.3,
      "atmosphere.end": 9.0,
      "atmosphere.haze": 0.1,
      "atmosphere.base_height": 1.0,
      "outputs": rw.Outputs.of("rgb", "depth"),
    }
  )
  settings.check()
  for switch in SWITCHES:
    if switch.feature != "full resolution":  # it needs the temporal filter: not offered without it
      settings.replace(switch.changes).check()


def test_only_what_the_scene_uses_is_listed() -> None:
  with _renderer(_scene(glass=False, lamps=2), {**rw.FAST, "gi.enabled": False}) as r:
    profile = r.profile(warmup=0, repeats=1, features=True)
  assert profile.features is not None
  assert [row.feature for row in profile.features.rows] == ["shadows"]  # no glass, 2 lamps, nothing moves, FAST
  assert profile.features.lights == 2 and profile.features.lights_per_cell is None


def test_glass_and_lamps_are_listed_with_the_setting_and_the_image_change(tmp_path: Path) -> None:
  with _renderer(_scene(glass=True, lamps=20), {"reflections.enabled": False, "aa.mode": "none"}) as r:
    profile = r.profile(warmup=0, repeats=1, features=True)
  costs = profile.features
  assert costs is not None
  rows = {row.feature: row for row in costs.rows}
  assert {"glass", "glass layers", "shadows", "shadow casters", "exact lights", "indirect light"} <= set(rows)
  assert not {"reflections", "temporal filter", "full resolution", "bloom", "area lights"} & set(rows)
  assert rows["glass"].changes == {"transparency.enabled": False}
  assert (rows["glass"].pixels_changed or 0.0) > 0.1  # the pane covers the middle
  assert (rows["glass"].mean_change or 0.0) > 0.01
  assert costs.lights == 20 and costs.lights_per_cell is not None and 0.0 < costs.lights_per_cell <= 20.0
  assert [row.saved_ms for row in costs.rows] == sorted((row.saved_ms for row in costs.rows), reverse=True)
  assert all(row.share == pytest.approx(row.saved_ms / costs.frame_ms) for row in costs.rows)
  assert "transparency.enabled=False" in str(profile)
  profile.write_json(tmp_path / "p.json")
  assert len(json.loads((tmp_path / "p.json").read_text())["features"]["rows"]) == len(rows)


def test_the_renderer_goes_on_as_if_nothing_had_run() -> None:
  """The same frames with and without a cost measurement in between: equal bits, while the temporal
  filter is still settling, with per-world values and a moved camera."""
  images = []
  for features in (False, True):
    with _renderer(_scene(glass=True, lamps=6), {}, randomised=True) as r:
      r.camera_pose.assign(
        np.array([[[0.3, 0.1, 4.0, 0.0, 0.0, 0.0, 1.0]], [[-0.3, 0.0, 3.5, 0.0, 0.0, 0.0, 1.0]]], np.float32)
      )
      colors = r.per_world["instance.color"]
      assert isinstance(colors, wp.array)
      colors.assign(colors.numpy() * np.array([[[1.0]], [[0.5]]], np.float32))
      r.render()
      settings, arrays = r.settings, r.outputs.rgb
      r.profile(warmup=0, repeats=1, features=features)
      assert r.settings == settings and r.outputs.rgb is arrays
      images.append([_rgb(r)])
      for _ in range(3):
        r.render()
        images[-1].append(_rgb(r))
  for without, with_costs in zip(*images, strict=True):
    np.testing.assert_array_equal(without, with_costs)


def test_the_second_renderer_draws_the_same_image() -> None:
  """What the caller wrote (camera, per-world colors, clip, color table) is in the timed frames."""
  with _renderer(_scene(glass=True, lamps=3), {}, randomised=True) as r:
    r.camera_pose.assign(np.array([[[0.3, 0.1, 4.0, 0.0, 0.0, 0.0, 1.0]], [[-0.3, 0.0, 3.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    colors = r.per_world["instance.color"]
    assert isinstance(colors, wp.array)
    colors.assign(colors.numpy() * np.array([[[1.0]], [[0.5]]], np.float32))
    r.set_clip(zfar=3.8)
    r.set_lut("warm")
    r.render()
    with _twin(r) as twin:
      twin.render()
      np.testing.assert_array_equal(_rgb(r), _rgb(twin))


def test_no_memory_for_the_second_renderer_is_a_clear_error(monkeypatch: pytest.MonkeyPatch) -> None:
  def full(_: object) -> None:
    raise RuntimeError("Failed to allocate 9 bytes on device 'cpu'")

  with _renderer(_scene(glass=False, lamps=1), {"gi.enabled": False}) as r:
    monkeypatch.setattr(feature_costs, "_twin", full)
    with pytest.raises(MemoryError, match="second renderer"):
      r.profile(warmup=0, repeats=1, features=True)
