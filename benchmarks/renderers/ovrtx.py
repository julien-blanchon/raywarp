# /// script
# requires-python = "==3.12.*"
# dependencies = ["ovrtx==0.7.0.*", "ovstage==0.4.0.*", "numpy"]
# [tool.uv]
# extra-index-url = ["https://pypi.nvidia.com"]
# ///
"""NVIDIA OVRTX (Omniverse RTX) on the scene's USD. It has no worlds: one tiled product holds one
view of the same stage per world, the layout Isaac Lab's tiled camera uses. The scene never moves,
so it updates nothing between frames."""

import math
from pathlib import Path

import numpy as np
import ovrtx
import ovstage

from benchmarks import measure
from benchmarks.scene import View

TRACED = "real-time path tracing, indirect light and soft shadows traced every frame, denoised"
MODES = {
  "default": f"{TRACED}; 3 bounces; shaded below the output size and upscaled by DLSS",
  "glass": f"{TRACED}; 3 bounces and 16 more through glass and mirrors; shaded below the output size and upscaled by DLSS",
  "native": f"{TRACED}; 3 bounces; every pixel shaded (DLAA)",
}
DLSS = {"default": "auto", "glass": "auto", "native": "rtxaa"}
GLASS_BOUNCES = {"default": 0, "glass": 16, "native": 0}  # on top of OVRTX's 3; 0 is its default
APERTURE_MM = 20.955
PRODUCT = "/Render/Benchmark"
LIGHTS = ("DistantLight", "DomeLight", "SphereLight", "RectLight", "DiskLight", "CylinderLight")
STAGE_TIME = 1  # the ovstage version every frame reads

# Eco mode skips frames of a still scene: off, or it would not render what is timed.
LAYER = """#usda 1.0
(
    subLayers = [@{stage}@]
    upAxis = "Z"
    metersPerUnit = 1
)
def Scope "BenchmarkCameras"
{{
{cameras}
}}
def Scope "Render"
{{
    def RenderVar "LdrColor"
    {{
        uniform string sourceName = "LdrColor"
    }}
    def RenderProduct "Benchmark" (
        prepend apiSchemas = ["OmniRtxSettingsCommonAdvancedAPI_1", "OmniRtxSettingsRtAdvancedAPI_1", "OmniRtxPostTonemapAPI_1"]
    )
    {{
        rel camera = [{targets}]
        uniform int2 resolution = ({width}, {height})
        rel orderedVars = </Render/LdrColor>
        custom token[] omni:rtx:waitForEvents = ["AllLoadingFinished", "OnlyOnFirstRequest"]
        custom token omni:rtx:rendermode = "RealTimePathTracing"
        custom token omni:rtx:post:dlss:execMode = "{dlss}"
        custom token omni:rtx:post:tonemap:operator = "acesApproximation"
        custom bool omni:rtx:rt:ecoMode:enabled = false
        custom uint omni:rtx:rtpt:extraSpecularAndTransmissiveBounces = {bounces}
    }}
}}
"""
CAMERA = """    def Camera "c{index}" (
        prepend apiSchemas = ["OmniRtxCameraExposureAPI_1"]
    )
    {{
        float focalLength = {focal}
        float horizontalAperture = {aperture_x}
        float verticalAperture = {aperture_y}
        float2 clippingRange = (0.01, 10000)
        float exposure:fStop = 5
        float exposure:iso = 100
        float exposure:time = {shutter}
        matrix4d xformOp:transform = {matrix}
        uniform token[] xformOpOrder = ["xformOp:transform"]
    }}"""


def camera(index: int, view: View, job: measure.Job) -> str:
  matrix = np.eye(4)
  matrix[:3, :3] = view.axes().T  # USD matrices multiply row vectors
  matrix[3, :3] = view.eye
  return CAMERA.format(
    index=index,
    focal=APERTURE_MM / (2.0 * math.tan(math.radians(view.fovy) / 2.0)),
    aperture_x=APERTURE_MM * job.width / job.height,
    aperture_y=APERTURE_MM,
    shutter=25.0 / 2.0**job.scene.ev100,  # EV100 = log2(fStop^2 / time)
    matrix="(" + ", ".join(str(tuple(row)) for row in matrix.tolist()) + ")",
  )


def layer(job: measure.Job) -> Path:
  """Writes the USD layer that adds the cameras and the tiled product to the scene."""
  columns = math.ceil(math.sqrt(job.worlds))
  text = LAYER.format(
    stage=job.file("usd").resolve(),
    cameras="\n".join(camera(i, view, job) for i, view in enumerate(job.views)),
    targets=", ".join(f"</BenchmarkCameras/c{i}>" for i in range(job.worlds)),
    width=columns * job.width,
    height=math.ceil(job.worlds / columns) * job.height,
    dlss=DLSS[job.mode],
    bounces=GLASS_BOUNCES[job.mode],
  )
  path = job.out.with_suffix(".usda").resolve()
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_text(text)
  return path


def follow_usdlux(stage: ovstage.Stage) -> None:
  """Reads every light as the UsdLux specification says, as raywarp and Cycles do. OVRTX's
  default is an older reading."""
  lights = stage.query(ovstage.Filter([ovstage.Predicate("usd-prim-type", ovstage.FilterOp.IN, LIGHTS)]))
  version = np.full(lights.result().total_prim_count, 2505, np.int32)
  stage.write_attribute(lights, "omni:rtx:usdluxVersion", STAGE_TIME, version, is_array=False).wait()


def load(job: measure.Job) -> measure.Loaded:
  config = ovrtx.RendererConfig(log_file_path=str(job.out.with_suffix(".ovrtx.log")), enable_global_cache_root=True)
  renderer = ovrtx.Renderer(config=config)
  stage = ovstage.Stage("benchmark")
  renderer.attach_ovstage(stage)
  ovstage.population.open_usd(stage, str(layer(job)), ordinal=STAGE_TIME)
  follow_usdlux(stage)
  stage.advance_write_floor(STAGE_TIME, ovstage.Scope.ALL).wait()

  def draw(device: ovrtx.Device) -> np.ndarray | None:
    """Renders one frame and waits until its image is ready on `device`; returns world 0 from the
    CPU."""
    outputs = renderer.step(render_products={PRODUCT}, delta_time=1.0 / 30.0, ordinal=STAGE_TIME)
    color = next(iter(outputs[PRODUCT].frames[0].render_vars.values())).map(device=device)
    try:
      return np.from_dlpack(color)[: job.height, : job.width, :3].copy() if device == ovrtx.Device.CPU else None
    finally:
      color.unmap()

  return measure.Loaded(
    render=lambda: draw(ovrtx.Device.CUDA),
    sync=lambda: None,  # `draw` has waited already
    image=lambda: draw(ovrtx.Device.CPU),
    versions=("ovrtx", "ovstage"),
  )


if __name__ == "__main__":
  measure.main(MODES, load)
