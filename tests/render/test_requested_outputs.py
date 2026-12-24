"""Only the requested outputs are shown: the images TAA, contact AO and the deferred display keep
for themselves (jittered depth, motion, encoded hdr) are never handed to the caller."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
import warp as wp

import raywarp as rw

_XML = """
  <mujoco>
    <worldbody>
      <light pos="0 0 3" dir="0 0 -1"/>
      <geom type="plane" size="3 3 0.1"/>
      <geom type="box" pos="0 0 0.3" size="0.2 0.2 0.3"/>
      <camera name="cam" pos="0 -2 1.5" xyaxes="1 0 0 0 0.6 0.8"/>
    </worldbody>
  </mujoco>
"""


def _shown(outputs) -> set[str]:
  return {f.name for f in dataclasses.fields(outputs) if getattr(outputs, f.name) is not None} - {"cameras", "_torch"}


@pytest.mark.library_defaults
def test_internal_images_are_not_outputs(scene) -> None:
  s = scene(_XML, cam_res=(24, 16), outputs=rw.Outputs.of("rgb"), **rw.BALANCED).render()
  assert s.r.settings.written_outputs().kinds > {"rgb", "depth", "motion"}  # TAA's own images
  assert _shown(s.r.outputs) == _shown(s.r.outputs.cameras[0]) == {"rgb"}
  with pytest.raises(ValueError, match="cannot bind output buffer 'depth'"):
    s.r.bind_outputs(depth=wp.zeros((1, 24 * 16), dtype=float, device=s.r.device))
  with pytest.raises(ValueError, match=r"point_cloud needs the depth output: add it"):
    s.r.point_cloud(None)
  with pytest.raises(ValueError, match=r"nocs needs the depth and seg outputs: add them"):
    s.r.nocs(s.d)


@pytest.mark.library_defaults
def test_an_output_appears_with_its_setting(scene) -> None:
  """Asked for later, the same buffer kinds are shown; taken back, they are hidden again."""
  s = scene(_XML, cam_res=(24, 16), outputs=rw.Outputs.of("rgb"), **rw.BALANCED).render()
  s.r.update_settings(outputs=rw.Outputs.of("rgb", "depth", "seg", "motion"))
  s.render()
  assert _shown(s.r.outputs) == {"rgb", "depth", "seg", "motion"}
  assert int(s.r.point_cloud(None).count.numpy()[0]) > 0
  assert np.ptp(s.r.nocs(s.d).numpy()) > 0
  s.r.update_settings(outputs=rw.Outputs.of("rgb"))
  assert _shown(s.r.render(s.d)) == {"rgb"}


def test_an_output_that_is_off_names_the_request(scene) -> None:
  pytest.importorskip("torch")
  out = scene(_XML, cam_res=(24, 16), outputs=rw.Outputs.of("rgb", "seg")).render().r.outputs.torch()
  assert set(out) == {"rgb", "seg"} and "depth" not in out and out.get("depth") is None
  with pytest.raises(KeyError, match=r'outputs=rw\.Outputs\.of\("rgb", "seg", "depth"\)'):
    out["depth"]
  with pytest.raises(KeyError, match=r'of\("rgb", "seg", motion=rw\.settings\.MotionOutput\(status=True\)\)'):
    out["flow_status"]
