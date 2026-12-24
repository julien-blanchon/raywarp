"""Batched physically based renderer written in NVIDIA Warp (`import raywarp as rw`).

The public surface is small: these names, three submodules and the adapters.

* Scene: `Scene`, `SceneBuilder`, `Material`, `Light` (host, format-neutral) and the lighting rig
  added to any scene (`Lighting`, `Headlight`: an adapter's `lighting=`, `Scene.with_lighting`);
  `upload` builds the `GpuScene` the kernels read, with `SceneOptions` (texture storage, emissive
  panels, environment sun) and `AssetCache` (an edited scene reuses what did not change). Enums,
  flags, texture references, IES profiles, `read_hdr` and the `.rayw` cache: `rw.scene`.
* Rendering: `Renderer` (`render`, `capture` -> `RenderGraph`, `explain`, ...), `RenderSettings`
  and the presets `FAST`, `BALANCED` (the default) and `QUALITY`, plain dicts of fields
  (`RenderSettings().replace(rw.FAST)`), `Outputs` (what is written) ->
  `RenderOutputs` (world-major arrays), `CameraSpec`, `PerWorld` (per-world randomisable tables),
  `StaleBinding`; `Renderer.warm` prepares a configuration ahead, in the background (every cache
  its first frame reads). Settings
  groups and output specs: `rw.settings`. Per-world texture randomization of the material
  tables: `rw.randomize`.
* Adapters, one import each (they need their extras): `import raywarp.integrations.mujoco` then
  `rw.integrations.mujoco.scene(mjm, m)` (MuJoCo Warp, aliased); `import raywarp.formats.usd` (USD
  stages, `[usd]` extra); `import raywarp.integrations.newton` (Newton models; the drop-ins
  `raywarp.integrations.newton.sensor.SensorCamera`,
  `raywarp.integrations.newton.headless.ViewerRaywarpHeadless`); `raywarp.integrations.isaaclab`
  (Isaac Lab's camera renderer).
"""

import importlib as _importlib
from typing import TYPE_CHECKING as _TYPE_CHECKING

if _TYPE_CHECKING:
  from raywarp import randomize as randomize
  from raywarp import scene as scene
  from raywarp import settings as settings
  from raywarp.core.outputs.render_outputs import RenderOutputs as RenderOutputs
  from raywarp.core.pipeline.gpu_scene.binding import StaleBinding as StaleBinding
  from raywarp.core.pipeline.gpu_scene.gpu_scene import CameraSpec as CameraSpec
  from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene as GpuScene
  from raywarp.core.pipeline.graph import RenderGraph as RenderGraph
  from raywarp.core.pipeline.renderer import Renderer as Renderer
  from raywarp.core.pipeline.textures.dynamic import DynamicTexture as DynamicTexture
  from raywarp.core.pipeline.textures.dynamic import DynamicTextureBank as DynamicTextureBank
  from raywarp.core.pipeline.upload.assets import AssetCache as AssetCache
  from raywarp.core.pipeline.upload.build import upload as upload
  from raywarp.core.pipeline.upload.options import SceneOptions as SceneOptions
  from raywarp.core.pipeline.worlds.sharing import PerWorld as PerWorld
  from raywarp.core.post.decals import make_decal as make_decal
  from raywarp.core.post.grading.lut import load_cube_lut as load_cube_lut
  from raywarp.core.post.grading.lut import lut_preset as lut_preset
  from raywarp.core.sensors.lidar import LidarConfig as LidarConfig
  from raywarp.core.sensors.lidar import LidarNoise as LidarNoise
  from raywarp.core.sensors.lidar import LidarPattern as LidarPattern
  from raywarp.core.sensors.lidar import LidarSensor as LidarSensor
  from raywarp.scene import Light as Light
  from raywarp.scene import Material as Material
  from raywarp.scene import Scene as Scene
  from raywarp.scene import SceneBuilder as SceneBuilder
  from raywarp.scene.lighting.rig import Headlight as Headlight
  from raywarp.scene.lighting.rig import Lighting as Lighting
  from raywarp.settings import BALANCED as BALANCED
  from raywarp.settings import FAST as FAST
  from raywarp.settings import QUALITY as QUALITY
  from raywarp.settings import Outputs as Outputs
  from raywarp.settings import RenderSettings as RenderSettings
  from raywarp.settings.surfaces import TextureStorage as TextureStorage

# Public exports imported lazily on first access (`__getattr__`, PEP 562): `import raywarp`
# and `raywarp --help` stay near-instant without eagerly loading NumPy, Warp, or GPU kernels.
_LAZY: dict[str, tuple[str, str | None]] = {
  "AssetCache": ("raywarp.core.pipeline.upload.assets", "AssetCache"),
  "BALANCED": ("raywarp.settings", "BALANCED"),
  "CameraSpec": ("raywarp.core.pipeline.gpu_scene.gpu_scene", "CameraSpec"),
  "DynamicTexture": ("raywarp.core.pipeline.textures.dynamic", "DynamicTexture"),
  "DynamicTextureBank": ("raywarp.core.pipeline.textures.dynamic", "DynamicTextureBank"),
  "FAST": ("raywarp.settings", "FAST"),
  "GpuScene": ("raywarp.core.pipeline.gpu_scene.gpu_scene", "GpuScene"),
  "Headlight": ("raywarp.scene.lighting.rig", "Headlight"),
  "LidarConfig": ("raywarp.core.sensors.lidar", "LidarConfig"),
  "LidarNoise": ("raywarp.core.sensors.lidar", "LidarNoise"),
  "LidarPattern": ("raywarp.core.sensors.lidar", "LidarPattern"),
  "LidarSensor": ("raywarp.core.sensors.lidar", "LidarSensor"),
  "Light": ("raywarp.scene", "Light"),
  "Lighting": ("raywarp.scene.lighting.rig", "Lighting"),
  "Material": ("raywarp.scene", "Material"),
  "Outputs": ("raywarp.settings", "Outputs"),
  "PerWorld": ("raywarp.core.pipeline.worlds.sharing", "PerWorld"),
  "QUALITY": ("raywarp.settings", "QUALITY"),
  "RenderGraph": ("raywarp.core.pipeline.graph", "RenderGraph"),
  "RenderOutputs": ("raywarp.core.outputs.render_outputs", "RenderOutputs"),
  "RenderSettings": ("raywarp.settings", "RenderSettings"),
  "Renderer": ("raywarp.core.pipeline.renderer", "Renderer"),
  "Scene": ("raywarp.scene", "Scene"),
  "SceneBuilder": ("raywarp.scene", "SceneBuilder"),
  "SceneOptions": ("raywarp.core.pipeline.upload.options", "SceneOptions"),
  "StaleBinding": ("raywarp.core.pipeline.gpu_scene.binding", "StaleBinding"),
  "TextureStorage": ("raywarp.settings.surfaces", "TextureStorage"),
  "load_cube_lut": ("raywarp.core.post.grading.lut", "load_cube_lut"),
  "lut_preset": ("raywarp.core.post.grading.lut", "lut_preset"),
  "make_decal": ("raywarp.core.post.decals", "make_decal"),
  "randomize": ("raywarp.randomize", None),
  "scene": ("raywarp.scene", None),
  "settings": ("raywarp.settings", None),
  "upload": ("raywarp.core.pipeline.upload.build", "upload"),
}


def __getattr__(name: str) -> object:
  """The lazily imported names of `_LAZY` (module attribute access, PEP 562)."""
  found = _LAZY.get(name)
  if found is None:
    raise AttributeError(f"module 'raywarp' has no attribute {name!r}")
  module = _importlib.import_module(found[0])
  value = module if found[1] is None else getattr(module, found[1])
  globals()[name] = value
  return value


def __dir__() -> list[str]:
  """The module's names with the lazily imported ones (`dir(rw)`, completion; PEP 562)."""
  return sorted({*globals(), *_LAZY})
