# /// script
# requires-python = "==3.13.*"
# dependencies = ["bpy==5.1.*", "numpy"]
# ///
"""The path-traced image the report compares every renderer with: Blender Cycles on the scene's own
.blend file, with the same camera, exposure and tone curve. Called by `python -m benchmarks
reference`. Blender's USD import changes lights and materials, so a scene without a
.blend has no such image."""

import argparse
import math
import tempfile
from pathlib import Path

import bpy
import mathutils
import numpy as np

from benchmarks import measure
from benchmarks import scene as scenes

SAMPLES = 2048
NITS = 683.0  # luminance of one unit of radiance: every scene's .blend is built with this factor


def aces(x: np.ndarray) -> np.ndarray:
  """The ACES approximation the renderers use (OVRTX's `acesApproximation`, raywarp's
  "aces_rtx")."""
  return np.clip(x * (2.51 * x + 0.03) / (x * (2.43 * x + 0.59) + 0.14), 0.0, 1.0)


def srgb(x: np.ndarray) -> np.ndarray:
  return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.maximum(x, 1e-9) ** (1 / 2.4) - 0.055)


def use_gpu() -> None:
  """Cycles on the GPU with OptiX."""
  preferences = bpy.context.preferences.addons["cycles"].preferences
  preferences.compute_device_type = "OPTIX"
  preferences.get_devices()
  for device in preferences.devices:
    device.use = device.type == "OPTIX"
  if not any(device.use for device in preferences.devices):
    raise RuntimeError("Cycles sees no OptiX GPU")
  bpy.context.scene.cycles.device = "GPU"


def render(scene: scenes.Scene, width: int, height: int) -> np.ndarray:
  """(height, width, 3) luminance in nits, before exposure."""
  bpy.ops.wm.open_mainfile(filepath=str(scene.file("blend").resolve()), use_scripts=False)
  use_gpu()
  stage = bpy.context.scene
  camera = bpy.data.objects.new("benchmark", bpy.data.cameras.new("benchmark"))
  camera.data.sensor_fit = "VERTICAL"
  camera.data.angle_y = math.radians(scene.view.fovy)
  camera.data.clip_start = 0.01
  camera.matrix_world = mathutils.Matrix.LocRotScale(scene.view.eye, mathutils.Matrix(scene.view.axes().tolist()), None)
  stage.collection.objects.link(camera)
  stage.camera = camera
  stage.render.engine = "CYCLES"
  stage.render.resolution_x, stage.render.resolution_y, stage.render.resolution_percentage = width, height, 100
  stage.cycles.samples = SAMPLES
  stage.cycles.use_denoising = True
  # Nothing that loses light: no clamp, no blur behind glass, equal bounces of each kind.
  cycles = stage.cycles
  cycles.max_bounces = cycles.diffuse_bounces = cycles.glossy_bounces = cycles.transmission_bounces = 24
  cycles.transparent_max_bounces = 64
  cycles.sample_clamp_direct = cycles.sample_clamp_indirect = cycles.blur_glossy = 0.0
  stage.render.image_settings.file_format = "OPEN_EXR"
  with tempfile.TemporaryDirectory() as folder:
    stage.render.filepath = f"{folder}/reference.exr"
    bpy.ops.render.render(write_still=True)
    image = bpy.data.images.load(stage.render.filepath)
    pixels = np.empty(width * height * image.channels, np.float32)
    image.pixels.foreach_get(pixels)
  return pixels.reshape(height, width, -1)[::-1, :, :3] * NITS


def main() -> None:
  p = argparse.ArgumentParser(description=__doc__)
  p.add_argument("--scene", required=True)
  p.add_argument("--width", type=int, required=True)
  p.add_argument("--height", type=int, required=True)
  p.add_argument("--image", type=Path, required=True)
  a = p.parse_args()
  scene = scenes.load(a.scene)
  exposed = render(scene, a.width, a.height) / 2.0**scene.ev100
  measure.write_png(a.image, (srgb(aces(exposed)) * 255.0 + 0.5).astype(np.uint8))


if __name__ == "__main__":
  main()
