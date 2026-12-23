"""The indirect light of worlds whose lights the simulator puts at different places."""

from __future__ import annotations

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw
from raywarp.core.trace.optix import gi_rays
from raywarp.core.trace.optix.gi_rays import ProbeTracer
from raywarp.integrations import mujoco as mj

_CUDA = pytest.param("cuda:0", marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="OptiX needs CUDA"))
# A room cut in two by a wall: a lamp lights the half it is in.
_LAMP = '<light pos="-1 0 .9" dir="0 0 -1" type="point" diffuse="1 1 1" castshadow="true"/>'
_ROOMS = """<mujoco><worldbody>
  <geom type="plane" size="2 1 .1" rgba=".8 .7 .6 1"/>
  <geom type="box" size=".05 1 .6" pos="0 0 .6" rgba=".8 .3 .2 1"/>
  <geom type="box" size="2 .05 .6" pos="0 1 .6" rgba=".3 .4 .8 1"/>
  <geom type="box" size="2 1 .05" pos="0 0 1.25" rgba=".7 .7 .7 1"/>
  {lamp}
</worldbody></mujoco>"""


def _render(device: str, *steps: tuple[float, ...], lamp: str = _LAMP) -> tuple[np.ndarray, bool]:
  """The indirect light of the last frame, and whether the worlds share their shadow rays: before
  frame k, world w's lamp is put at x = steps[k][w]. World w's walls are its own."""
  nworld = len(steps[0])
  with wp.ScopedDevice(device):
    mjm = mujoco.MjModel.from_xml_string(_ROOMS.replace("{lamp}", lamp))
    mjd = mujoco.MjData(mjm)
    mujoco.mj_forward(mjm, mjd)
    m, d = mjw.put_model(mjm), mjw.put_data(mjm, mjd, nworld=nworld)
    settings = rw.RenderSettings(
      gi=rw.settings.GI(enabled=True, spacing=0.3, rays=64),
      outputs=rw.Outputs.of("indirect"),
      performance=rw.settings.Performance(traversal="software" if device == "cpu" else "optix"),
    )
    r = rw.Renderer(
      mj.scene(mjm, m),
      nworld=nworld,
      cameras=[rw.CameraSpec(fovy=90.0)],
      resolution=(32, 16),
      per_world=rw.PerWorld(material=["instance.color"]),
      settings=settings,
    )
    r.camera_pose.assign(np.tile(np.array([[0.0, -2.5, 0.6, 0.7071, 0.0, 0.0, 0.7071]], np.float32), (nworld, 1, 1)))
    colors = r.per_world["instance.color"]
    assert isinstance(colors, wp.array)
    shade = colors.numpy()
    shade[..., :3] *= np.linspace(1.0, 0.8, nworld)[:, None, None]
    colors.assign(shade)
    for places in steps:
      at = d.light_xpos.numpy()
      at[:, 0, 0] = places
      d.light_xpos.assign(at)
      r.render(d)
    image = required(r.outputs.indirect).numpy().copy()
    gi = r._baked.gi
    assert gi is not None
    in_place = gi.groups.in_place
    r.close()
  return image, in_place


@pytest.mark.parametrize("device", ["cpu", _CUDA])
def test_each_world_has_the_shadows_of_its_own_lamps(device: str, monkeypatch: pytest.MonkeyPatch) -> None:
  """A lamp on the other side of the wall lights the other half: shadow rays traced once for all
  worlds would light the half of world 0's lamp. Lamps that stand still share them, for the same
  image as with rays of their own; one put elsewhere later counts two frames after."""
  still, moved = (-1.0, -1.0, -1.0), (-1.0, 1.0, 0.9)
  runs = ((moved,), (still,), (still, moved, moved))
  images = [_render(device, *steps) for steps in runs]
  assert [in_place for _, in_place in images] == [False, True, False]
  monkeypatch.setattr(ProbeTracer, "_lights_stand_still", lambda *_: False)
  own = [_render(device, *steps)[0] for steps in runs]
  assert np.abs(own[0][1] - own[0][0]).mean() > 0.3 * own[0][0].mean()  # the lamp's place matters
  for (image, _), expected in zip(images, own, strict=True):
    np.testing.assert_allclose(image, expected, rtol=1e-3, atol=1e-3 * float(expected.mean()))


def test_worlds_that_cannot_share_shadows_do_not_check_their_lamps(monkeypatch: pytest.MonkeyPatch) -> None:
  """Glass gives each world rays of its own: nothing to share, no check of the lamps each frame."""
  monkeypatch.setattr(gi_rays, "_has_static_transparency", lambda _: True)
  assert not _render("cpu", (-1.0, -1.0))[1]


def test_a_carried_lamp_does_not_share_its_shadows() -> None:
  """A lamp on a moving body is never taken for one that stands still, wherever the worlds have it
  at the bake."""
  carried = f'<body mocap="true"><geom type="sphere" size=".02"/>{_LAMP}</body>'
  jointed = f'<body><freejoint/><geom type="sphere" size=".02"/>{_LAMP}</body>'
  assert not _render("cpu", (-1.0, -1.0), lamp=jointed)[1]
  assert _render("cpu", (-1.0, -1.0), lamp=carried)[1]  # a mocap body nobody moves: checked each frame
