"""A load that drops something says so once, and MuJoCo's report names what MuJoCo would draw."""

from __future__ import annotations

import warnings
from typing import TYPE_CHECKING, Final

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.integrations.mujoco import Options, scene
from raywarp.scene.model.report import LoadReport

if TYPE_CHECKING:
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene

_XML: Final = """
<mujoco>
  <asset>
    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.3 0.5 0.7" rgb2="0 0 0" width="16" height="96"/>
    <material name="mirror" reflectance="0.2"/>
  </asset>
  <worldbody>
    <geom name="floor" type="plane" size="0 0 0.1" material="mirror"/>
    <geom name="ball" type="sphere" pos="0 0 1" size="0.2" material="mirror"/>
    <site name="grip" pos="0 0 1"/>
    <site name="hidden" pos="0 0 1" group="4"/>
    <body pos="0 0 2"><joint name="hinge" type="hinge"/><geom size="0.1"/><site name="end" rgba="1 0 0 0"/></body>
  </worldbody>
  <tendon>
    <spatial name="cable"><site site="grip"/><site site="end"/></spatial>
    <fixed name="coupled"><joint joint="hinge" coef="1"/></fixed>
  </tendon>
</mujoco>
"""
_PLAIN: Final = '<mujoco><worldbody><geom type="plane" size="1 1 0.1"/></worldbody></mujoco>'


def _load(xml: str, adapter: Options) -> GpuScene[mjw.Data]:
  """The scene of `xml` on the CPU."""
  mjm = mujoco.MjModel.from_xml_string(xml)
  with wp.ScopedDevice("cpu"):
    return scene(mjm, mjw.put_model(mjm), adapter=adapter)


def test_mujoco_names_what_it_leaves_out() -> None:
  """Mirrors (planes and boxes only), visible sites, spatial tendons and haze: one warning."""
  with pytest.warns(UserWarning, match="mujoco: ignored:") as caught:
    gpu = _load(_XML, Options())
  assert len(caught) == 1
  assert caught[0].filename == __file__
  assert gpu.report.dropped == {
    "mujoco.material.reflectance(mirror)": 1,
    "mujoco.site": 1,
    "mujoco.tendon(spatial)": 1,
    "mujoco.visual.haze": 1,
  }
  assert gpu.report.examples["mujoco.material.reflectance(mirror)"] == "floor"
  assert gpu.report.examples["mujoco.tendon(spatial)"] == "cable"


def test_mujoco_reports_only_what_is_shown() -> None:
  """Without the skybox there is no haze; a plain model loads without a warning."""
  with pytest.warns(UserWarning):
    assert "mujoco.visual.haze" not in _load(_XML, Options(use_skybox=False)).report.dropped
  with warnings.catch_warnings():
    warnings.simplefilter("error")
    assert not _load(_PLAIN, Options()).report.dropped


def test_upload_warns_once_with_the_most_frequent() -> None:
  """The three most frequent drops are named, the others counted."""
  report = LoadReport(source="kitchen.usd")
  for n, name in enumerate(("a", "b", "c", "d"), 1):
    report.drop(name, f"/World/{name}", n)
  vertices = np.asarray([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)
  builder = rw.SceneBuilder()
  builder.add_mesh(vertices, np.asarray([[0, 1, 2]], np.int32))
  host = builder.build()
  host.report.merge(report)
  with pytest.warns(UserWarning, match=r"d x4 \(e\.g\. /World/d\), c x3 .*, b x2 .* and 1 more kinds") as caught:
    rw.upload(host, "cpu")
  assert len(caught) == 1


def test_an_unnamed_object_is_no_example() -> None:
  """The warning said "(e.g. )" for a material without a name; the next one with a name is taken."""
  report = LoadReport("scene.usd")
  report.drop("material.fuzz", "")
  with pytest.warns(UserWarning, match=r"ignored: material\.fuzz x1\. The load report"):
    report.warn(stacklevel=1)
  report.drop("material.fuzz", "velvet")
  with pytest.warns(UserWarning, match=r"material\.fuzz x2 \(e\.g\. velvet\)"):
    report.warn(stacklevel=1)
