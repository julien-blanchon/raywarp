"""OptiX frames of a scene with glass, coats and panel lights, with one part switched off."""

import subprocess
import sys

import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw
from raywarp.core.pipeline.platform.device import device_caps
from raywarp.core.trace.optix_backend import OptixBackend

pytestmark = pytest.mark.skipif(
  not wp.is_cuda_available() or OptixBackend.device_reason(device_caps("cuda:0")) is not None, reason="needs OptiX"
)


def _scene() -> rw.SceneBuilder:
  """A textured floor, a mirror, a coated, a glass and a glowing ball, under four kinds of light."""
  b = rw.SceneBuilder()
  rng = np.random.default_rng(0)
  picture = b.add_texture((rng.random((32, 32, 3)) * 255).astype(np.uint8))
  textures = ((rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(picture)),)
  corners = np.array([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]]) * 2.0
  floor = b.add_mesh(corners, [[0, 1, 2], [0, 2, 3]], uvs=[[0, 0], [1, 0], [1, 1], [0, 1]])
  b.add_instance("mesh", mesh=floor, material=b.add_material(rw.Material(textures=textures)))
  shapes = (
    ("box", (0.1, 0.4, 0.4), (0.9, 0.0, 0.4), rw.Material(base_metalness=1.0, specular_roughness=0.1)),
    ("sphere", (0.3, 0.0, 0.0), (0.0, 0.0, 0.3), rw.Material(transmission_weight=1.0, specular_roughness=0.0)),
    ("sphere", (0.3, 0.0, 0.0), (-0.7, 0.3, 0.3), rw.Material(coat_weight=1.0, base_color=(0.5, 0.02, 0.02))),
    ("sphere", (0.1, 0.0, 0.0), (0.4, -0.5, 0.1), rw.Material(emission_luminance=3e3)),
  )
  for kind, size, pos, material in shapes:
    b.add_instance(kind, size=size, xform=np.c_[np.eye(3), pos], material=b.add_material(material))
  b.add_light(rw.Light.sun((-0.4, 0.5, -0.8), illuminance=3e4))
  b.add_light(rw.Light.point((0.8, -0.8, 2.0), intensity=2e4))
  b.add_light(rw.Light.rect((0.0, 1.5, 1.5), (0.0, -1.0, -0.6), 0.8, 0.4, intensity=8e3))
  b.add_light(rw.Light.sphere((-1.4, 0.8, 1.2), 0.1, intensity=5e4))
  return b


def render(off: str) -> None:
  """Renders three frames without `off`; an invalid address in a program raises here."""
  wp.set_device("cuda:0")
  settings = rw.RenderSettings().replace({f"{off}.enabled": False, "outputs": rw.Outputs.of("hdr")})
  settings = settings.replace({"performance.traversal": "optix"})
  sky = np.full((8, 16, 3), 0.5, np.float32)
  scene = rw.upload(_scene().build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=3e3)))
  with rw.Renderer(scene, nworld=2, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(64, 48), settings=settings) as r:
    tilt = wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 1.1)
    r.camera_pose.assign(np.tile(np.array([0.0, -2.2, 1.3, *tilt], np.float32), (2, 1, 1)))
    for _ in range(3):
      r.render()
      wp.synchronize()
    image = required(r.outputs.hdr).numpy()
  assert np.isfinite(image).all()
  assert image.mean() > 1.0


@pytest.mark.parametrize("off", ["shadows", "reflections", "gi", "transparency"])
def test_a_frame_without_one_part_of_the_lighting(off: str):
  """In its own process: an invalid address in a program breaks every later test of this one."""
  code = f"import sys; sys.path[:0] = {sys.path!r}; from test_switched_off import render; render({off!r})"
  run = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
  assert run.returncode == 0, run.stderr[-2000:]
