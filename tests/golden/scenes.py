"""The golden scenes: one entry per rendering feature. To cover a new feature, add an entry here
and run `pytest tests/golden --update-golden`."""

from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import TYPE_CHECKING, Final, Literal

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

import raywarp as rw
import raywarp.formats.usd
import raywarp.integrations.mujoco

if TYPE_CHECKING:
  from collections.abc import Mapping

SCENES: Final = Path(__file__).parents[1] / "data" / "scenes"
RESOLUTION: Final = (96, 64)

type Vec3 = tuple[float, float, float]
type Aov = Literal["albedo", "normal", "depth", "seg", "roughness", "metallic"]
type View = tuple[Vec3, Vec3, float]  # eye, target, vertical field of view [degrees]

PRESETS: Final[dict[str, Mapping[str, object]]] = {
  "still": {"aa.mode": "none", "lighting.contact_ao": 0.0},  # one frame, no temporal history
  **rw.settings.PRESETS,
}
# A coarse probe grid: seconds instead of minutes on the CPU.
GI: Final[dict[str, object]] = {
  "gi.enabled": True,
  "gi.rays": 1024,  # the library's default; the test session's is 64
  "gi.spacing": 0.5,
  "gi.max_probes": 1024,
  "gi.bake_updates": 4,
}
ROOM: Final[dict[str, object]] = {**GI, "gi.bounds": ((-2.0, -2.0, 0.0), (2.0, 2.0, 2.6))}
HALL: Final[dict[str, object]] = {"lighting.light_grid": True, "shadows.max_casters": 8}
AOVS: Final[tuple[Aov, ...]] = ("albedo", "normal", "depth", "seg", "roughness", "metallic")


@dataclasses.dataclass(frozen=True)
class Golden:
  """One reference image: `settings` over `preset`, seen from `view`, after `frames` renders."""

  file: str
  view: View
  settings: Mapping[str, object] = dataclasses.field(default_factory=dict)
  preset: str = "still"
  frames: int = 1
  pan: Vec3 = (0.0, 0.0, 0.0)  # camera translation per frame [m]
  aovs: tuple[Aov, ...] = ()  # compared instead of the color image, side by side
  moving: tuple[str, ...] = ()  # the instances with a pose per world


CORNELL: Final[View] = ((0, -3.85, 1.0), (0, 0, 1.0), 38.0)
GRID: Final[View] = ((0, -6.2, 1.5), (0, 0, 1.4), 35.0)
OUTDOOR: Final[View] = ((0, -4.0, 1.5), (0, 0.2, 0.4), 50.0)
PANES: Final[View] = ((0, -4.0, 1.8), (0, 0.3, 0.5), 60.0)
MIRROR: Final[View] = ((0, -3.5, 1.0), (0, 1.0, 0.7), 55.0)
AREA: Final[View] = ((0, -3.2, 1.6), (0, 0, 0.4), 55.0)
HALL_VIEW: Final[View] = ((-5.2, -5.2, 1.7), (2.0, 2.0, 0.6), 70.0)
FIXTURES: Final[View] = ((0, -7.5, 1.6), (0, 0.5, 1.0), 62.0)
BRUSHED: Final[View] = ((0, -4.2, 1.8), (0, 0, 0.35), 45.0)
FOOT: Final[View] = ((0, -2.6, 1.5), (0.05, 0, 0.12), 38.0)
GEOMS: Final[View] = ((0, -3.2, 1.5), (0, 0.4, 0.2), 50.0)
BODIES: Final = ("/World/Box", "/World/Cylinder", "/World/Ball", "/World/Floating")
CONTACT: Final = {"lighting.contact_ao": 1.0}

GOLDEN: Final[dict[str, Golden]] = {
  # Lights and shadows
  "light_rect": Golden("cornell_rect.usda", CORNELL),
  "light_sphere": Golden("cornell_sphere.usda", CORNELL),
  "light_shapes": Golden("lights_area.usda", ((0, -7.5, 1.0), (0, 0, 0.6), 50.0)),
  "light_punctual": Golden("lights_punctual.usda", ((0, -8.5, 0.9), (0, 0, 0.6), 50.0)),
  "light_ies": Golden("ies_fixtures.usda", FIXTURES),
  "light_grid": Golden("many_lights.usda", HALL_VIEW, HALL),
  "light_grid_ies": Golden("ies_many.usda", HALL_VIEW, HALL),
  "shadow_sun": Golden("shadows.usda", ((0, -3.5, 1.6), (0, 0.5, 0.3), 55.0)),
  "shadow_area_samples": Golden("shadows_area.usda", AREA, {"shadows.samples": 4}),
  "shadow_penumbra": Golden("shadows_area.usda", AREA, {"shadows.filter": "penumbra"}),
  "shadow_glass_clear": Golden("glass.usda", PANES, {"transparency.enabled": True, "shadows.translucent": "clear"}),
  # Environment and global illumination
  "sky": Golden("environment.usda", OUTDOOR),
  "sky_tilted": Golden("environment_tilted.usda", OUTDOOR),
  "gi_window": Golden("gi_window.usda", ((1.8, -1.8, 1.6), (-1.0, 0.3, 0.6), 75.0), ROOM),
  "gi_emissive": Golden("gi_emissive.usda", ((1.8, -1.8, 1.7), (-0.6, 0.4, 0.4), 75.0), ROOM),
  "contact_ao": Golden("contact_ao.usda", FOOT, CONTACT, moving=BODIES),
  "contact_ao_taa": Golden("contact_ao.usda", FOOT, CONTACT, preset="balanced", frames=16, moving=BODIES),
  "fog": Golden("environment.usda", OUTDOOR, {"atmosphere.haze": 0.15, "atmosphere.height_falloff": 0.5}),
  # Materials
  "metal_rough": Golden("materials_hdri.usda", GRID),
  "metal_rough_sun": Golden("materials_sun.usda", GRID, {"environment.enabled": False}),
  "anisotropy": Golden("layered_anisotropy_hdri.usda", BRUSHED),
  "fuzz": Golden("layered_fuzz.usda", ((0, -3.8, 1.0), (0, 0, 0.3), 45.0)),
  "coat": Golden("layered_coat.usda", ((0, -3.4, 1.4), (0, 0.05, 0.3), 40.0)),
  "detail_normal": Golden("layered_detail.usda", ((0, -3.0, 1.4), (0, 0, 0.1), 45.0)),
  "furnace": Golden("layered_furnace.usda", ((0, -4.0, 0.0), (0, 0, 0.0), 50.0)),
  "textures": Golden("textures.usda", ((0, -2.6, 0.8), (0, 0, 0.75), 50.0)),
  "texture_lod": Golden("textures.usda", ((3.0, -1.0, 0.3), (3.0, 40.0, 0.0), 60.0)),
  "unlit": Golden("textures.usda", ((0, -2.6, 0.8), (0, 0, 0.75), 50.0), {"surfaces.shading": "unlit"}),
  "cutouts": Golden("cutouts.usda", ((0, -4.0, 1.2), (0, 1.0, 0.9), 55.0)),
  "glass_alpha": Golden("glass.usda", PANES, {"transparency.enabled": True}),
  "glass_transmission": Golden("layered_glass.usda", ((0, -3.6, 1.2), (0, 0, 0.85), 45.0), {"transparency.enabled": True}),
  "reflections": Golden("reflections.usda", MIRROR),
  # Geometry
  "meshes": Golden("meshes.usda", ((0, -3.2, 1.4), (0, 0.5, 0.3), 50.0)),
  "instancing": Golden("instancing.usda", ((0, -3.0, 1.6), (0, 8.0, 0.0), 60.0)),
  "mujoco": Golden("geoms.xml", GEOMS),
  # Presets, image processing, outputs
  "fast": Golden("geoms.xml", GEOMS, preset="fast"),
  "fast_glass": Golden("glass.usda", PANES, preset="fast"),
  "balanced": Golden("geoms.xml", GEOMS, preset="balanced", frames=4, pan=(0.02, 0.0, 0.0)),
  "quality": Golden("reflections.usda", MIRROR, preset="quality", frames=4),
  "supersampling": Golden("geoms.xml", GEOMS, {"aa.spp": 2}),
  "upscale": Golden("geoms.xml", GEOMS, {"aa.scale": 2 / 3, "aa.mode": "taa"}, frames=16),
  "post": Golden(
    "reflections.usda",
    MIRROR,
    {
      "post.tone_mapper": "agx",
      "post.bloom_strength": 0.1,
      "grading.kelvin": 4500.0,
      "sensor.vignette": (-0.5, 0.0, 0.0),
    },
  ),
  "aovs": Golden("textures.usda", ((0, -2.6, 0.8), (0, 0, 0.75), 50.0), aovs=AOVS),
}


def settings(golden: Golden, traversal: str) -> rw.RenderSettings:
  """The complete settings of a golden scene (probes off unless it asks for them)."""
  changes = {"gi.enabled": False, **PRESETS[golden.preset], **golden.settings, "performance.traversal": traversal}
  return rw.RenderSettings().replace(**changes, outputs=rw.Outputs.of("rgb", *golden.aovs))


def render(golden: Golden, device: str, traversal: str) -> np.ndarray:
  """The (height, width, 3) uint8 image of a golden scene."""
  path = SCENES / golden.file
  with wp.ScopedDevice(device):
    if path.suffix == ".usda":
      return _frames(golden, rw.formats.usd.scene(str(path), cache=None), None, traversal)
    model = mujoco.MjModel.from_xml_path(str(path))
    state = mujoco.MjData(model)
    mujoco.mj_forward(model, state)
    scene = rw.integrations.mujoco.scene(model, mjw.put_model(model))
    return _frames(golden, scene, mjw.put_data(model, state, nworld=1), traversal)


def _frames[S](golden: Golden, scene: rw.GpuScene[S], state: S, traversal: str) -> np.ndarray:
  """Renders the frames of a golden scene and returns the last one's image."""
  eye, target, fovy = golden.view
  camera = rw.CameraSpec(fovy=fovy)
  per_world = rw.PerWorld(pose=list(golden.moving)) if golden.moving else None
  renderer = rw.Renderer(
    scene, nworld=1, cameras=[camera], resolution=RESOLUTION, settings=settings(golden, traversal), per_world=per_world
  )
  try:
    quat = _look_at(eye, target)
    for k in range(golden.frames):
      position = np.add(eye, np.multiply(golden.pan, k))
      renderer.camera_pose.assign(np.array([[[*position, *quat]]], np.float32))
      renderer.render(state, seed=k)
    images = [_display(name, getattr(renderer.outputs, name).numpy()[0, 0]) for name in golden.aovs or ("rgb",)]
    return np.concatenate(images, axis=1)
  finally:
    renderer.close()


def _look_at(eye: Vec3, target: Vec3) -> wp.quatf:
  back = np.subtract(eye, target)
  back /= np.linalg.norm(back)
  right = np.cross((0.0, 0.0, 1.0), back)
  right /= np.linalg.norm(right)
  return wp.quat_from_matrix(wp.mat33f(*np.stack([right, np.cross(back, right), back], axis=1).astype(np.float32).ravel()))


def _display(name: str, values: np.ndarray) -> np.ndarray:
  """An auxiliary output as a uint8 color image."""
  values = values.reshape(*values.shape[:2], -1)
  match name:
    case "rgb":
      return values[..., :3]
    case "normal":
      image = values[..., :3] * 0.5 + 0.5
    case "depth":
      image = np.repeat(np.where(values > 0, 1.0 / (1.0 + np.maximum(values, 0.0)), 0.0), 3, axis=2)
    case "seg":  # a distinct color per id
      image = (values[..., :1].astype(np.int64) + 2) * np.array([67, 129, 211]) % 256 / 255.0
    case _:
      image = values[..., :3] if values.shape[2] >= 3 else np.repeat(values[..., :1], 3, axis=2)
  return (np.clip(image, 0.0, 1.0) * 255.0 + 0.5).astype(np.uint8)
