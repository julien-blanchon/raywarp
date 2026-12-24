"""The per-frame validation: what it reports, when, and once; and stale captured graphs."""

import math
from collections.abc import Callable

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp
from conftest import NO_GI, whole_table
from fixtures.host_worlds import host_renderer

import raywarp as rw
import raywarp.integrations.mujoco
from raywarp.core.pipeline import graph
from raywarp.core.pipeline.gpu_scene.binding import StaleBinding
from raywarp.core.pipeline.platform import bake_cache, tuning
from raywarp.core.pipeline.worlds.validator_kernels import EPOCH_MASK, Word

NWORLD = 2

_XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <camera name="cam" pos="0 -3 1.2" xyaxes="1 0 0 0 0.35 1"/>
    <geom type="plane" size="3 3 0.1" rgba="0.7 0.7 0.7 1"/>
    <geom name="top" type="box" pos="0 0 0.3" size="0.2 0.2 0.2" rgba="0.8 0.3 0.2 1"/>
    <body pos="0.8 0 0.3"><freejoint/><geom type="sphere" size="0.2"/></body>
  </worldbody>
</mujoco>
"""

_SETTINGS = rw.RenderSettings(gi=NO_GI, outputs=rw.Outputs.of("rgb"), performance=rw.settings.Performance(traversal="software"))


def _mj() -> tuple[mujoco.MjModel, mjw.Model, mjw.Data]:
  """(mjm, m, d) of `_XML` with NWORLD worlds."""
  mjm = mujoco.MjModel.from_xml_string(_XML)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  m = mjw.put_model(mjm)
  d = mjw.put_data(mjm, mjd, nworld=NWORLD)
  return mjm, m, d


def _renderer(mjm: mujoco.MjModel, m: mjw.Model, per_world: rw.PerWorld | None = None) -> rw.Renderer[mjw.Data]:
  """A Renderer of `_XML` (`NWORLD` worlds, `_SETTINGS`)."""
  return rw.Renderer(
    rw.integrations.mujoco.scene(mjm, m),
    nworld=NWORLD,
    cameras=["cam"],
    resolution=(16, 12),
    settings=_SETTINGS,
    per_world=per_world,
  )


def test_the_first_render_raises_for_its_own_inputs():
  """A script that renders once gets the error too, also without a color output or for `active`."""
  mjm, m, d = _mj()
  r = _renderer(mjm, m, rw.PerWorld(light=["strength"]))
  strength = r.per_world["light.strength"]
  strength.assign(np.full((NWORLD, 1), np.nan, np.float32))
  with pytest.raises(ValueError, match=r"light\.strength in \[0, inf\]: world 0 has nan"):
    r.render(d)
  strength.assign(np.ones((NWORLD, 1), np.float32))
  r.render(d)
  r.close()
  r = _renderer(mjm, m)
  with pytest.raises(ValueError, match=r"active=\.\.\."):
    r.render(d, active=wp.array([0, NWORLD], dtype=wp.int32))


def test_close_raises_for_the_last_frame_once_released():
  mjm, m, d = _mj()
  for body_fails in (False, True):
    r = _renderer(mjm, m, rw.PerWorld(env=["id"]))
    with pytest.raises(KeyError if body_fails else ValueError) as raised, r:
      r.render(d)
      r.per_world["env.id"].assign(np.array([0, 7], np.int32))
      r.render(d)
      if body_fails:
        raise KeyError("the caller's own")
    message = raised.value.__notes__[0] if body_fails else str(raised.value)
    assert "env.id must be in" in message
    assert r._closed and not hasattr(r, "_buffers")
    r.close()  # reported once


def test_a_late_copy_of_a_reported_error_does_not_raise_again():
  """An error word that lands after the error was reported and fixed does not raise again."""
  mjm, m, d = _mj()
  r = _renderer(mjm, m, rw.PerWorld(env=["id"]))
  r.render(d)
  r.per_world["env.id"].assign(np.array([0, 7], np.int32))
  r.render(d)  # its check flags env.id
  host = r._watch.validator.host
  reported = host.numpy().copy()
  wp.synchronize()  # `poll` never waits: on a busy GPU the word lands later
  with pytest.raises(ValueError, match=r"env\.id"):
    r.render(d)
  whole_table(r.per_world["env.id"]).zero_()
  host.numpy()[:] = reported  # the reported frame's copy lands only now
  r.render(d)
  r.render(d)


def _counting[**P](fn: Callable[P, None], calls: list[int]) -> Callable[P, None]:
  """`fn`, appending 1 to `calls` on each call."""

  def counted(*args: P.args, **kwargs: P.kwargs) -> None:
    calls.append(1)
    fn(*args, **kwargs)

  return counted


def test_validate_every_checks_one_frame_in_n():
  """`tuning.validate_every=3` checks frames 0, 3, 6; an error is raised by the frame after its
  check."""
  mjm, m, d = _mj()
  r = _renderer(mjm, m, rw.PerWorld(env=["id"]))
  checks: list[int] = []
  check = r._watch.validator.check
  r._watch.validator.check = _counting(check, checks)
  with tuning.override(validate_every=3):
    for _ in range(6):
      r.render(d)
  assert len(checks) == 2
  r.per_world["env.id"].assign(np.array([0, 7], np.int32))
  r.render(d)  # frame 6: checks, flags env.id
  wp.synchronize()  # `poll` never waits: on a busy GPU the word lands later
  with pytest.raises(ValueError, match=r"env\.id"):
    r.render(d)


def test_a_move_undone_before_the_poll_still_raises():
  """Shared scenery moved for one frame and moved back raises once."""
  mjm, m, d = _mj()
  r = _renderer(mjm, m)
  r.render(d)
  assert r.layout.nshared
  pos = d.geom_xpos.numpy().copy()
  top = mujoco.mj_name2id(mjm, mujoco.mjtObj.mjOBJ_GEOM, "top")
  moved = pos.copy()
  moved[:, top, 0] += 0.1
  d.geom_xpos.assign(moved)
  r.render(d)  # its check flags the move
  d.geom_xpos.assign(pos)
  wp.synchronize()  # `poll` never waits: on a busy GPU the word lands later
  with pytest.raises(ValueError, match=r"shared scenery \(back in place by now\) moved or changed"):
    r.render(d)
  r.render(d)
  r.render(d)


class _FakeRenderer:
  """A `graph.Replayable` whose graph array is swapped by the test."""

  def __init__(self, array: wp.array) -> None:
    self.device = wp.get_device("cpu")
    self.array = array

  def _graph_version(self) -> int:
    return 0

  def _graph_arrays(self, sim: None) -> dict[str, wp.array]:
    return {"instance.pos": self.array}

  def _before_replay(self, sim: None) -> None:
    pass

  def _replayed(self) -> None:
    pass


class _FakeSegments:
  """Counts replays."""

  def __init__(self) -> None:
    self.launches = 0

  def launch(self) -> None:
    self.launches += 1


def test_graph_replay_rejects_an_array_of_another_shape_at_the_captured_address():
  """An array of another shape at the captured address is stale."""
  base = wp.zeros(64, dtype=wp.vec3, device="cpu")
  r = _FakeRenderer(base)
  segments = _FakeSegments()
  g = graph.RenderGraph(r, segments, None)  # pyrefly: ignore[bad-argument-type]  # a stand-in for the @final CUDA-graph Segments
  g.launch()
  assert segments.launches == 1
  r.array = wp.array(ptr=base.ptr, shape=(32,), dtype=wp.vec3, device="cpu")  # same address, other shape
  with pytest.raises(StaleBinding, match=r"instance\.pos"):
    g.launch()
  assert segments.launches == 1


def test_the_validation_inputs_name_every_field_the_kernel_reads():
  """`Validator._inputs` names every field of the validation kernel's struct (a missing one would
  read as 0)."""
  from raywarp.core.pipeline.worlds.validator_kernels import Checked

  mjm, m, d = _mj()
  r = _renderer(mjm, m)
  r.render(d)
  validator = r._watch.validator
  snap = validator.snapshot if validator.snapshot is not None else validator._unshared
  named = validator._inputs(None, r.debug.frame(d), snap=snap, npose=0, instance_type=r.scene.instance_type)
  assert set(named) == set(bake_cache.fields(Checked()))


def _word(epoch: int, *bits: Word) -> int:
  """A host validation word: `epoch` (wrapped to EPOCH_MASK) above the flag `bits`."""
  from raywarp.core.pipeline.worlds.validator_kernels import EPOCH_MASK, EPOCH_SHIFT

  return ((epoch & EPOCH_MASK) << EPOCH_SHIFT) | sum(int(b) for b in bits)


@pytest.mark.parametrize("start", [5, EPOCH_MASK])
def test_poll_reads_crafted_words(start: int):
  """A word of another epoch is ignored; the current one gives its flags; the epoch wraps at 20
  bits."""
  from raywarp.core.pipeline.worlds import validator as validate

  mjm, m, d = _mj()
  r = _renderer(mjm, m)
  r.render(d)
  validator = r._watch.validator
  validator.epoch = start
  host = validator.host.numpy()
  host[0] = _word(start - 1, Word.ENV_ID, Word.COLOR)
  assert validator.poll() == validate.NO_FLAGS and validator.epoch == start
  host[0] = _word(start, Word.MESH_ID, Word.CASTERS)
  assert validator.poll() == validate.NO_FLAGS._replace(mesh_id=True, casters=True)
  assert validator.epoch == start + 1  # wraps in the word: 2^20 reads as 0
  host[0] = _word(start + 1, Word.EXPOSURE)
  assert validator.poll() == validate.NO_FLAGS._replace(exposure=True)
  host[0] = _word(start + 2)  # current epoch, no flag
  assert validator.poll() == validate.NO_FLAGS and validator.epoch == start + 2


def _host_renderer(per_world: rw.PerWorld) -> rw.Renderer[None]:
  """Two worlds of a host scene: a floor, a box, a point light without a falloff window."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6)))
  b.add_instance("box", material=grey, size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], path="floor")
  b.add_instance("box", material=grey, size=(0.2, 0.2, 0.2), xform=np.c_[np.eye(3), [0.0, 0.0, 0.2]], path="box")
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=10.0, radius=0.05, xform=np.c_[np.eye(3), [0, 0, 2.0]]))
  towards_y = (math.sqrt(0.5), 0.0, 0.0, math.sqrt(0.5))
  settings = {"outputs": rw.Outputs.of("rgb"), "exposure.mode": "auto"}
  return host_renderer(
    b.build(), (0.0, -3.0, 1.0), towards_y, fovy=60.0, res=(16, 12), nworld=NWORLD, per_world=per_world, settings=settings
  )


def test_an_unbounded_light_range_is_a_valid_per_world_value():
  """A per-world light.range may be infinite or finite; NaN raises."""
  with _host_renderer(rw.PerWorld(light=["range"])) as r:
    table = r.per_world["light.range"]
    assert np.isinf(table.numpy()).all()
    r.render()
    r.render()
    windows = table.numpy().copy()
    windows[1] = 1.5
    table.assign(windows)
    image = r.render().rgb
    r.render()
    assert image is not None
    rgb = image.numpy()
    assert not np.array_equal(rgb[0], rgb[1])  # world 1's window cuts the floor's far light
    windows[1] = np.nan
    table.assign(windows)
    r.render()
    with pytest.raises(ValueError, match=r"light\.range in \[0, inf\]: world 1 has nan"):
      r.render()


def test_a_range_error_names_the_failing_field_only():
  """An out-of-range value names its field, world, value and count, no other table."""
  with _host_renderer(rw.PerWorld(light=["cutoff", "strength"], material=["base_metalness"])) as r:
    r.render()
    table = r.per_world["light.cutoff"]
    cutoff = table.numpy().copy()
    cutoff[1] = 200.0
    table.assign(cutoff)
    r.render()
    with pytest.raises(ValueError, match=r"light\.cutoff in \[0, 180\]: world 1 has 200 \(1 values\)") as err:
      r.render()
  assert "light.strength" not in str(err.value) and "base_metalness" not in str(err.value)


def test_validate_every_in_capture_gates_on_device(monkeypatch: pytest.MonkeyPatch):
  """In a captured graph: 0 never checks, 1 always, n once in n replays, counted on the device."""
  mjm, m, d = _mj()
  r = _renderer(mjm, m)
  r.render(d)  # warm up
  watch = r._watch
  frame = r.debug.frame(d)
  checks: list[int] = []
  conds: list[wp.array] = []
  monkeypatch.setattr(watch.validator, "check", lambda *a, **k: checks.append(1))

  def fake_capture_if(condition, *, on_true=None, on_false=None, device=None):
    conds.append(condition)
    if on_true is not None and bool(condition.numpy()[0]):
      on_true()

  monkeypatch.setattr(wp, "capture_if", fake_capture_if)

  watch.end(d, frame, r.features, every=0, capturing=True)
  assert not checks and not conds

  watch.end(d, frame, r.features, every=1, capturing=True)
  assert len(checks) == 1 and not conds

  checks.clear()
  for _ in range(6):
    watch.end(d, frame, r.features, every=3, capturing=True)
  assert len(conds) == 6 and len(checks) == 2


def test_fused_validator_catches_camera_pose_and_world_id():
  """Non-finite camera poses and out-of-range active worlds raise."""
  with _host_renderer(rw.PerWorld()) as r:
    r.render()
    pose = r.camera_pose.numpy().copy()
    pose[1, 0, 0] = np.nan
    r.camera_pose.assign(pose)
    r.render()
    with pytest.raises(ValueError, match="camera"):
      r.render()
    pose[1, 0, 0] = 0.0
    r.camera_pose.assign(pose)
    r.render()
    r.render()
    bad_worlds = wp.array(np.array([0, 99], np.int32), dtype=wp.int32, device="cpu")
    r.render(active=bad_worlds)
    with pytest.raises(ValueError, match="active"):
      r.render()


@pytest.mark.parametrize("field", ["fuzz_color", "coat_color", "tex_affine", "uv_world"])
def test_a_nan_in_any_declared_material_table_is_reported(field: str) -> None:
  """NaN in a vector or matrix table raises too."""
  with _host_renderer(rw.PerWorld(material=[field])) as r:
    r.render()
    table = r.per_world[f"material.{field}"]
    values = table.numpy().copy()
    values.reshape(-1)[-1] = np.nan
    table.assign(values)
    r.render()
    with pytest.raises(ValueError, match=rf"material\.{field} in \[.*\]: world {NWORLD - 1} has nan \(1 values\)"):
      r.render()
