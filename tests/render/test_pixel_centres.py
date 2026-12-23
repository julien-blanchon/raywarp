"""The geometry outputs beside a TAA image are those of the pixel-centre rays: TAA moves the image's
rays by up to half a pixel every frame, and may trace a smaller image. None of it reaches depth,
labels, normals, points or motion."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final, Literal

import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp
from conftest import MjScene, make_scene, traversal_device

import raywarp as rw

if TYPE_CHECKING:
  from raywarp.settings.fields import OutputKind

type Traversal = Literal["software", "optix"]

# A checkered floor, a mesh and a sphere that moves: edges at every depth.
_XML: Final = """
<mujoco>
  <asset>
    <texture name="checker" type="2d" builtin="checker" rgb1="0.8 0.7 0.6" rgb2="0.2 0.3 0.4" width="64" height="64"/>
    <material name="checker" texture="checker" texrepeat="6 6"/>
    <mesh name="ico" scale="0.2 0.2 0.2"
      vertex="0 1 1.618  0 -1 1.618  0 1 -1.618  0 -1 -1.618  1 1.618 0  -1 1.618 0
              1 -1.618 0  -1 -1.618 0  1.618 0 1  -1.618 0 1  1.618 0 -1  -1.618 0 -1"/>
  </asset>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="3 3 0.1" material="checker"/>
    <geom type="box" pos="0.6 0.2 0.3" size="0.2 0.2 0.2" euler="0 0 25" rgba="0.9 0.2 0.1 1"/>
    <geom type="mesh" mesh="ico" pos="-0.5 0.4 0.4" euler="20 30 10"/>
    PANE
    <body pos="0 0 0.4"><freejoint/><geom type="sphere" size="0.25" rgba="0.2 0.5 0.9 1"/></body>
    <camera name="cam" pos="0 -2.5 1.2" xyaxes="1 0 0 0 0.45 0.9"/>
  </worldbody>
</mujoco>
"""
_PANE: Final = '<geom type="box" pos="0.1 -0.6 0.3" size="0.25 0.01 0.2" rgba="0.5 0.8 1 0.4"/>'
GEOMETRY: Final[tuple[OutputKind, ...]] = (
  "depth", "seg", "semantic", "normal", "position", "albedo", "uv", "material", "roughness", "metallic", "emission", "motion",
)  # fmt: skip
NWORLD: Final = 2
FRAMES: Final = 4
SCALES: Final = pytest.mark.parametrize("scale", [1.0, 2 / 3])


def _frames(
  outputs: tuple[OutputKind, ...], *, taa: bool, traversal: Traversal, pane: bool = False, scale: float = 1.0
) -> list[dict[str, np.ndarray]]:
  """`FRAMES` renders with the sphere moving, each output's values per frame ("cloud": the point
  cloud, where depth is requested)."""
  with wp.ScopedDevice(traversal_device(traversal)):
    s: MjScene = make_scene(
      _XML.replace("PANE", _PANE if pane else ""),
      nworld=NWORLD,
      cam_res=(48, 36),
      outputs=rw.Outputs.of(
        *(kind for kind in outputs if kind != "motion"),
        **({"motion": rw.settings.MotionOutput(status=True)} if "motion" in outputs else {}),
      ),
      aa=rw.settings.AntiAliasing(mode="taa" if taa else "none", scale=scale),
      performance=rw.settings.Performance(traversal=traversal),
    )
    frames = []
    for i in range(FRAMES):
      qpos = np.tile(s.mjd.qpos, (NWORLD, 1)).astype(np.float32)
      qpos[:, 0] += 0.05 * i
      s.d.qpos = wp.array(qpos, dtype=float)
      mjw.forward(s.m, s.d)
      out = s.r.render(s.d)
      frame: dict[str, np.ndarray] = {str(kind): getattr(out, kind).numpy().copy() for kind in outputs}
      if "depth" in outputs:
        frame["cloud"] = s.r.point_cloud().points.numpy().copy()
      if "motion" in outputs and out.flow_status is not None:
        frame["flow_status"] = out.flow_status.numpy().copy()
      frames.append(frame)
    s.r.close()
  return frames


@pytest.mark.parametrize("traversal", ["software", "optix"])
@pytest.mark.parametrize(
  ("kinds", "pane", "scale"),
  [
    (("depth", "seg"), True, 1.0),
    (("motion", "depth"), True, 1.0),
    (GEOMETRY[:5], True, 1.0),
    (GEOMETRY, False, 1.0),
    (("depth", "seg"), True, 2 / 3),
    (GEOMETRY[:-1], False, 2 / 3),  # a smaller traced image has no motion output
  ],
)
def test_geometry_beside_taa_is_the_pixel_centres(
  kinds: tuple[OutputKind, ...], pane: bool, traversal: Traversal, scale: float
) -> None:
  """Every geometry output of every frame equals the one of a render without TAA: the labels
  exactly, the values to float rounding (the two renders' programs are compiled apart)."""
  shifted = _frames(("rgb", *kinds), taa=True, traversal=traversal, pane=pane, scale=scale)
  centred = _frames(("rgb", *kinds), taa=False, traversal=traversal, pane=pane)
  for i, (a, b) in enumerate(zip(shifted, centred, strict=True)):
    for name in a.keys() - {"rgb"}:
      rounding = 0.0 if np.issubdtype(a[name].dtype, np.integer) else 1e-5
      np.testing.assert_allclose(a[name], b[name], rtol=rounding, atol=rounding, err_msg=f"{name}, frame {i}")


@SCALES
@pytest.mark.parametrize("traversal", ["software", "optix"])
def test_the_taa_image_does_not_depend_on_the_geometry_outputs(traversal: Traversal, scale: float) -> None:
  """TAA reads the depth of its own shifted rays: asking for depth and labels changes no pixel."""
  alone = _frames(("rgb",), taa=True, traversal=traversal, scale=scale)
  beside = _frames(("rgb", "depth", "seg"), taa=True, traversal=traversal, scale=scale)
  for i, (a, b) in enumerate(zip(alone, beside, strict=True)):
    np.testing.assert_array_equal(a["rgb"], b["rgb"], err_msg=f"frame {i}")


@pytest.mark.parametrize("traversal", ["software", "optix"])
def test_motion_does_not_depend_on_the_other_outputs(traversal: Traversal) -> None:
  """Motion and its status alone, beside depth and beside an image are the same."""
  alone = _frames(("motion",), taa=False, traversal=traversal, pane=True)
  for others in (("depth",), ("rgb",), ("normal", "seg")):
    beside = _frames((*others, "motion"), taa=False, traversal=traversal, pane=True)
    for i, (a, b) in enumerate(zip(alone, beside, strict=True)):
      np.testing.assert_allclose(a["motion"], b["motion"], atol=1e-4, err_msg=f"beside {others}, frame {i}")
      np.testing.assert_array_equal(a["flow_status"], b["flow_status"], err_msg=f"beside {others}, frame {i}")
  assert max(np.abs(f["motion"]).max() for f in alone) > 0.1


@pytest.mark.parametrize("traversal", ["software", "optix"])
def test_one_output_of_cameras_of_two_sizes(traversal: Traversal) -> None:
  """An output that is neither rgb, depth nor labels, alone, in cameras of two sizes: each camera
  shows what it shows on its own."""
  sizes = (40, 32), (24, 16)
  with wp.ScopedDevice(traversal_device(traversal)):
    images = {}
    for name, shown in {"both": sizes, "large": sizes[:1], "small": sizes[1:]}.items():
      s = make_scene(
        _XML.replace("PANE", ""),
        cameras=[rw.CameraSpec(fovy=45.0, resolution=size) for size in shown],
        outputs=rw.Outputs.of("normal"),
        performance=rw.settings.Performance(traversal=traversal),
      )
      s.r.camera_pose.assign(np.tile(np.array([0.0, -2.5, 1.2, 0.5257, 0.0, 0.0, 0.8507], np.float32), (1, len(shown), 1)))
      out = s.r.render(s.d)
      images[name] = [cam.normal.numpy().copy() for cam in out.cameras if cam.normal is not None]
      s.r.close()
  for both, own in zip(images["both"], images["large"] + images["small"], strict=True):
    assert np.abs(own).max() > 0.5
    np.testing.assert_allclose(both, own, atol=1e-5)
