"""Renderer state across frames and setting changes: changed in place against built fresh, and what
a frame reports."""

from __future__ import annotations

import threading
import time
from collections.abc import Callable

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, required
from fixtures import feature_scenes as fs
from fixtures.host_worlds import host_renderer

import raywarp as rw
import raywarp.integrations.mujoco
from raywarp._base.records import record_field
from raywarp.settings.fields import DEFAULT_EV100

NWORLD = 2
# A table top shared by every world (welded to the world body), a free ball, a floor, a mesh.
XML = """
<mujoco>
  <asset>
    <mesh name="tet" vertex="0 0 0  0.2 0 0  0 0.2 0  0 0 0.2"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" castshadow="true"/>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.6 0.6 0.6 1"/>
    <body name="table" pos="0 0 0.4">
      <geom name="top" type="box" size="0.2 0.2 0.02" rgba="0.6 0.4 0.2 1"/>
    </body>
    <geom name="tet" type="mesh" mesh="tet" pos="0.5 0.3 0.05" rgba="0.2 0.7 0.3 1"/>
    <body name="ball" pos="0 0 0.8">
      <freejoint/>
      <geom name="ball" type="sphere" size="0.08" rgba="0.8 0.1 0.1 1"/>
    </body>
    <camera name="cam" pos="1.4 -1.4 1.3" xyaxes="1 1 0 -0.4 0.4 1"/>
  </worldbody>
</mujoco>
"""
SETTINGS = rw.RenderSettings(
  gi=NO_GI,
  outputs=rw.Outputs.of("rgb", "depth", "seg"),
  performance=rw.settings.Performance(traversal="software"),
  exposure=rw.settings.Exposure(mode="manual", ev100=DEFAULT_EV100),  # renders are compared across worlds and runs
)


def _mj() -> tuple[mujoco.MjModel, mjw.Model, mjw.Data]:
  """(mjm, m, d) of XML with NWORLD worlds, forward kinematics run."""
  mjm = mujoco.MjModel.from_xml_string(XML)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  m = mjw.put_model(mjm)
  d = mjw.put_data(mjm, mjd, nworld=NWORLD)
  mjw.forward(m, d)
  return mjm, m, d


def _geom(mjm: mujoco.MjModel, name: str) -> int:
  """The id of geom `name`."""
  return mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, name)


def _renderer[S](scene: rw.GpuScene[S], per_world: rw.PerWorld | None = None, **settings: object) -> rw.Renderer[S]:
  """A Renderer of `scene` (NWORLD worlds, camera "cam") with `settings` over SETTINGS."""
  return rw.Renderer(
    scene, nworld=NWORLD, cameras=["cam"], resolution=(32, 24), settings=SETTINGS.replace(**settings), per_world=per_world
  )


def _images[S](r: rw.Renderer[S], sim: S | None = None) -> np.ndarray:
  """(nworld, -1) rgb, depth and seg of one render."""
  out = r.render(sim)
  return np.concatenate(
    [
      required(out.rgb).numpy().reshape(NWORLD, -1).astype(np.float64),
      required(out.depth).numpy().reshape(NWORLD, -1),
      required(out.seg).numpy().reshape(NWORLD, -1),
    ],
    axis=1,
  )


def test_b4_translucent_shadow_mode_changes_with_update_settings():
  """Switching shadows.translucent in place renders as a Renderer made with the new mode."""
  views = [((0.5, 0.05 - 1e-3, 0.3), (0.5, 0.05, 0.0), 12.0)]
  base = {"outputs": rw.Outputs.of("hdr"), "performance.traversal": "software", "gi.enabled": False}
  rig = fs.load("glass", settings={**base, "shadows.translucent": "transmittance"}, res=(8, 8), views=views, device="cpu")
  rig.render()
  tinted = rig.hdr().copy()
  rig.r.update_settings(**{"shadows.translucent": "clear"})
  rig.render()
  changed = rig.hdr()
  assert not np.array_equal(changed, tinted)  # the view sees the pane's shadow
  fresh = fs.load("glass", settings={**base, "shadows.translucent": "clear"}, res=(8, 8), views=views, device="cpu")
  fresh.render()
  np.testing.assert_array_equal(changed, fresh.hdr())


def _panel_scene() -> rw.GpuScene[None]:
  """A floor under an emissive panel (made a two-sided rect light by the upload) and a sun."""
  b = rw.SceneBuilder()
  floor = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.6))
  glow = b.add_material(
    rw.Material(base_color=(0.0, 0.0, 0.0), specular_roughness=1.0, emission_luminance=50.0, emission_color=(1, 1, 1))
  )
  b.add_instance("plane", size=(5, 5, 0), material=floor)
  b.add_instance("box", size=(1.0, 1.0, 0.004), xform=np.c_[np.eye(3), [0, 0, 2]], material=glow)
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=1.0, angle=0.0, xform=np.eye(4)[:3]))
  return rw.upload(b.build(), device="cpu")


def _panel_renderer(scene: rw.GpuScene[None], panels: bool) -> rw.Renderer[None]:
  """A light-grid Renderer of `_panel_scene` looking down at the floor."""
  settings = {"lighting.light_grid": True, "lighting.emissive_lights": panels}
  return host_renderer(scene, (0, 0, 1), fovy=40.0, res=8, settings=settings)


def test_b6_light_grid_follows_the_settings_it_was_built_with():
  """Emissive panels switched on later light the floor: the light grid is rebuilt."""
  scene = _panel_scene()
  r = _panel_renderer(scene, panels=False)
  unlit = required(r.render().hdr).numpy().copy()
  r.update_settings(**{"lighting.emissive_lights": True})
  changed = required(r.render().hdr).numpy()
  assert changed.mean() > unlit.mean()  # the panel lights the floor
  np.testing.assert_array_equal(changed, required(_panel_renderer(scene, panels=True).render().hdr).numpy())


def test_b1_a_size_change_of_shared_scenery_raises():
  """A resized shared instance raises on the next frame, naming it."""
  mjm, m, d = _mj()
  scene = rw.integrations.mujoco.scene(mjm, m)
  r = _renderer(scene)
  top = _geom(mjm, "top")
  assert top in r.layout.shared_ids.tolist()
  _images(r, d)
  size = m.geom_size.numpy()
  size[:, top, :2] *= 2.5  # a much wider table top
  m.geom_size.assign(size)
  _images(r, d)  # checks: the shared top changed
  with pytest.raises(ValueError, match=r"shared scenery 'top' moved or changed after the first frame"):
    _images(r, d)  # reads the flag word


def test_b3_moved_error_clears_once_the_poses_are_restored():
  """Moved shared scenery raises once; with the poses restored, renders succeed."""
  mjm, m, d = _mj()
  scene = rw.integrations.mujoco.scene(mjm, m)
  r = _renderer(scene)
  _images(r, d)
  top = _geom(mjm, "top")
  pos = d.geom_xpos.numpy().copy()
  moved = pos.copy()
  moved[1, top, 1] += 0.1
  d.geom_xpos.assign(moved)
  _images(r, d)
  with pytest.raises(ValueError, match=r"'top' moved or changed.*PerWorld\(pose=\['top'\]\)"):
    _images(r, d)
  d.geom_xpos.assign(pos)
  _images(r, d)
  _images(r, d)
  _images(r, d)


def test_mesh_id_out_of_range_is_reported_and_clamped():
  """An out-of-range per-world mesh id renders clamped and raises on the next frame."""
  mjm, m, d = _mj()
  scene = rw.integrations.mujoco.scene(mjm, m)
  r = _renderer(scene, rw.PerWorld(mesh=["tet"]))
  base = _images(r, d)
  mesh = r.per_world.columns("instance.mesh", "tet")
  mesh.assign(np.full((NWORLD, 1), 5, np.int32))
  np.testing.assert_array_equal(_images(r, d), base)  # clamped to the only mesh
  with pytest.raises(ValueError, match=r"instance\.mesh"):
    _images(r, d)


def _watch_launches[**P, R](launch: Callable[P, R], running: list[int], early: list[str]) -> Callable[P, R]:
  """`launch` recording in `early` the kernels launched from the main thread while `running`."""

  def watched(*args: P.args, **kwargs: P.kwargs) -> R:
    """`launch`, recording an early launch's kernel key."""
    if threading.current_thread() is threading.main_thread() and running:
      early.append(str(getattr(args[0] if args else kwargs.get("kernel"), "key", "?")))
    return launch(*args, **kwargs)

  return watched


def test_first_render_waits_for_a_replaced_warmup(monkeypatch):
  """The first render launches nothing while any warm-up still compiles, also one that a settings
  change replaced."""
  from raywarp.core.pipeline import warmup

  running = []  # one entry per compile thread still running
  calls = []
  run = warmup.Warmup._run

  def slow_run(device: wp.DeviceLike, mods: list[wp.Module]) -> None:
    calls.append(1)
    running.append(1)
    time.sleep(1.0 if len(calls) <= 1 else 0.05)  # the constructor's warmup is the slow one
    run(device, mods)
    running.pop()

  monkeypatch.setattr(warmup.Warmup, "_run", staticmethod(slow_run))
  mjm, m, d = _mj()
  r = _renderer(rw.integrations.mujoco.scene(mjm, m), None, **rw.FAST)  # reflections off: turning them on compiles
  r.update_settings(**{"reflections.enabled": not r.settings.reflections.enabled})
  early: list[str] = []
  watched = _watch_launches(wp.launch, running, early)
  monkeypatch.setattr(wp, "launch", watched)
  r.render(d)
  assert len(calls) >= 2  # a second warm-up ran
  assert not early, f"launched before the first warm-up finished: {early}"


def test_instance_columns_assign_writes_the_matched_columns():
  """A Warp array of nworld rows and NumPy values that broadcast; another number of worlds
  raises."""
  mjm, m, _d = _mj()
  r = _renderer(rw.integrations.mujoco.scene(mjm, m), rw.PerWorld(material=["color"]))
  table = r.per_world["instance.color"]
  before = table.numpy().copy()
  cols = r.per_world.columns("instance.color", ["top", "ball"])
  cols.assign(wp.array(np.full((NWORLD, 2, 4), 0.25, np.float32), dtype=wp.vec4))
  after = table.numpy()
  idx = sorted([_geom(mjm, "top"), _geom(mjm, "ball")])
  np.testing.assert_array_equal(after[:, idx], 0.25)
  rest = np.setdiff1d(np.arange(after.shape[1]), idx)
  np.testing.assert_array_equal(after[:, rest], before[:, rest])
  cols.assign(np.array([0.5, 0.5, 0.5, 1.0], np.float32))
  np.testing.assert_array_equal(cols.numpy(), np.broadcast_to([0.5, 0.5, 0.5, 1.0], (NWORLD, 2, 4)))
  with pytest.raises(ValueError, match="nworld or 1"):
    cols.assign(wp.array(np.zeros((NWORLD + 1, 2, 4), np.float32), dtype=wp.vec4))


def test_per_world_writes_never_reconfigure():
  """A declared alpha compiles transparency at construction: writing translucent values changes no
  Features."""
  mjm, m, d = _mj()
  scene = rw.integrations.mujoco.scene(mjm, m)
  r = _renderer(scene, rw.PerWorld(material=["color"], alpha=True))
  features = r.features
  assert features.transparency
  _images(r, d)
  color = r.per_world["instance.color"]
  rgba = color.numpy().copy()
  rgba[..., 3] = 0.5
  color.assign(rgba)
  _images(r, d)
  assert r.features is features


def test_live_material_id_out_of_range_is_reported_and_clamped():
  """An out-of-range live material id renders clamped (it crashed the CPU) and raises on the next
  frame."""
  mjm, m, d = _mj()
  scene = rw.integrations.mujoco.scene(mjm, m)
  r = _renderer(scene)
  base = _images(r, d)
  ids = m.geom_matid.numpy()
  ids[..., _geom(mjm, "top")] = 3
  m.geom_matid.assign(ids)
  np.testing.assert_array_equal(_images(r, d), base)
  with pytest.raises(ValueError, match=r"instance\.material"):
    _images(r, d)


def test_set_clip_updates_the_lens_table_in_place():
  """`set_clip` writes the lens table in place: a captured graph keeps reading the same array."""
  mjm, m, _d = _mj()
  r = _renderer(rw.integrations.mujoco.scene(mjm, m))
  table = r._rig.lens
  r.set_clip(znear=0.25)
  assert r._rig.lens is table
  np.testing.assert_allclose(record_field(table.numpy(), "znear"), 0.25)


_TEXTURED = """
<mujoco>
  <asset>
    <texture name="grid" type="2d" builtin="checker" rgb1="1 1 1" rgb2="0 0 0" width="16" height="16"/>
    <material name="m" texture="grid"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="3 3 0.1" material="m"/>
    <camera name="cam" pos="0 -2.5 1.2" xyaxes="1 0 0 0 0.45 0.9"/>
  </worldbody>
</mujoco>
"""


def test_live_texture_id_out_of_range_is_reported_and_clamped():
  """An out-of-range live texture id renders clamped (it crashed the CPU) and raises on the next
  frame."""
  mjm = mujoco.MjModel.from_xml_string(_TEXTURED)
  m = mjw.put_model(mjm)
  d = mjw.make_data(mjm, nworld=NWORLD)
  mjw.forward(m, d)
  r = _renderer(rw.integrations.mujoco.scene(mjm, m))
  base = _images(r, d)
  tex = m.mat_texid.numpy()
  tex[tex >= 0] = 99
  m.mat_texid.assign(tex)
  np.testing.assert_array_equal(_images(r, d), base)
  with pytest.raises(ValueError, match=r"material\.texture"):
    _images(r, d)


def test_reset_worlds_rejects_a_wrong_mask_without_temporal_state():
  """A reset mask of another length or dtype raises, also without temporal state."""
  mjm, m, _d = _mj()
  with _renderer(rw.integrations.mujoco.scene(mjm, m)) as r:
    r.reset_worlds(wp.ones(NWORLD, dtype=wp.bool, device=r.device))
    for bad in (wp.ones(NWORLD + 1, dtype=wp.bool, device=r.device), wp.ones(NWORLD, dtype=wp.float32, device=r.device)):
      with pytest.raises(ValueError, match="reset_worlds"):
        r.reset_worlds(bad)  # pyrefly: ignore[bad-argument-type]  # under test: wrong shape, wrong dtype


def test_a_closed_renderer_refuses_every_call():
  """Render, settings, GI, resets and every setter raise after close; closing again does nothing."""
  mjm, m, d = _mj()
  r = _renderer(rw.integrations.mujoco.scene(mjm, m))
  r.render(d)
  r.close()
  calls = {
    "render": lambda: r.render(d),
    "update_settings": lambda: r.update_settings(**{"shadows.samples": 2}),
    "update_gi": r.update_gi,
    "reset_worlds": r.reset_worlds,
    "bind_per_world": lambda: r.bind_per_world("material.base_color", wp.zeros((1, 1), dtype=wp.vec4)),
    "set_camera_rays": lambda: r.set_camera_rays([]),
    "set_clip": lambda: r.set_clip(znear=0.01),
    "bind_outputs": r.bind_outputs,
    "set_semantics": lambda: r.set_semantics({}),
    "set_segment_table": lambda: r.set_segment_table(None),
  }
  for name, call in calls.items():
    with pytest.raises(RuntimeError, match=f"{name} after close"):
      call()
  r.close()


def test_a_failed_construction_releases_what_it_made(monkeypatch: pytest.MonkeyPatch) -> None:
  """A constructor that fails after it made its backend releases it."""
  from raywarp.core.pipeline import renderer as renderer_module

  closed: list[str] = []
  close = renderer_module.SoftwareBackend.close

  def recording(backend: object) -> None:
    closed.append("backend")
    close(backend)  # pyrefly: ignore[bad-argument-type]

  monkeypatch.setattr(renderer_module.SoftwareBackend, "close", recording)
  mjm, m, _d = _mj()
  bad = {"outputs": rw.Outputs.of("direct"), "surfaces.shading": "unlit"}
  with pytest.raises(ValueError, match="unlit"):
    _renderer(rw.integrations.mujoco.scene(mjm, m), **bad)
  assert closed == ["backend"]
