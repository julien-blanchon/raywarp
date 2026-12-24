"""Editing a scene file and loading it again: after every edit of `fixtures/edit_walk.py` the image
from the filled caches is the image of a copy of the files that nothing has seen before, loaded with
an empty cache. All in one process, so what is kept in memory is tested too."""

from __future__ import annotations

from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
from conftest import required

import raywarp as rw
import raywarp.formats.usd
import raywarp.integrations.mujoco
from tests.fixtures import edit_walk

_SETTINGS = {
  "outputs": rw.Outputs.of("hdr"),
  "gi": rw.settings.GI(enabled=True, max_probes=16, rays=8, bake_updates=1),
  "lighting": rw.settings.Lights(light_grid=True),
}


def _render[S](scene: rw.GpuScene[S], sim: S) -> np.ndarray:
  """The first image of `scene`."""
  camera = [rw.CameraSpec(fovy=50.0)]
  r = rw.Renderer(scene, nworld=1, cameras=camera, resolution=(48, 32), settings=rw.RenderSettings().replace(_SETTINGS))
  r.camera_pose.assign(np.array([[[0.0, -3.0, 2.0, 0.462, 0.0, 0.0, 0.887]]], np.float32))
  image = required(r.render(sim).hdr).numpy().copy()
  r.close()
  return image


def _image(path: Path) -> np.ndarray:
  """The first image of the scene file at `path`."""
  if path.suffix == ".usda":
    return _render(rw.formats.usd.scene(path), None)
  mujoco.mj_clearCache(mujoco.mj_getCache())  # it compares files by whole seconds
  mjm = mujoco.MjModel.from_xml_path(str(path))
  data = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, data)
  sim = mjw.put_data(mjm, data)
  sky = rw.Lighting(envmap=path.parent / "sky.png")
  return _render(rw.integrations.mujoco.scene(mjm, mjw.put_model(mjm), sim, lighting=sky), sim)


@pytest.mark.parametrize("scene_files", [edit_walk.usd, edit_walk.mjcf], ids=["usd", "mjcf"])
def test_every_edit_shows_as_in_a_new_scene(scene_files, monkeypatch, tmp_path):
  images: list[np.ndarray] = []
  wrong = []
  for k, (edit, world) in enumerate(edit_walk.walk()):
    monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "cache"))
    image = _image(edit_walk.write(scene_files(world), tmp_path / "scene", keep_mtime=edit.keep_mtime))
    monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / f"empty{k}"))
    if not np.array_equal(image, _image(edit_walk.write(scene_files(world), tmp_path / f"copy{k}"))):
      wrong.append(edit.name)
    elif edit.visible and np.array_equal(image, images[-1]):
      wrong.append(f"{edit.name}: no change to see")
    images.append(image)
  assert wrong == []
  np.testing.assert_array_equal(images[-2], images[-4])  # undo
  np.testing.assert_array_equal(images[-1], images[0])  # undo all
