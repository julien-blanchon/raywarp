"""The derived light table (`scene.lighting.derive`) -> the device's light slots, headlight, portals
and IES profiles. Called by `upload.upload`; the environment's suns are shaded after these lights
(`with_suns` gives their capabilities)."""

from __future__ import annotations

import dataclasses
from typing import Final

import numpy as np
import warp as wp

from raywarp.core.pipeline.gpu_scene.gpu_scene import EnvSuns, GpuHeadlight
from raywarp.core.pipeline.upload.reporting import report_mask
from raywarp.core.shade.lights.ies import IesLights
from raywarp.core.shade.lights.portals import HostPortals
from raywarp.scene.lighting import ies_profile
from raywarp.scene.lighting.derive import DerivedLights, LightInfo
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import LightKind, Rows


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class DisplayLights:
  """The CAMERA / AMBIENT / PORTAL rows of a host light table (`LightKind`).

  Attributes:
    headlight: the camera headlight (off without a CAMERA row).
    ambient: constant ambient radiance (zero without an AMBIENT row).
    portals: rectangular window/skylight portals (`UsdLuxPortalLight`).
  """

  headlight: GpuHeadlight
  ambient: tuple[float, float, float]
  portals: HostPortals = dataclasses.field(default_factory=HostPortals.empty)


def split_display(lights: DerivedLights) -> tuple[DerivedLights, DisplayLights]:
  """(the emitters of a host light table, its display lights and portals): CAMERA / AMBIENT /
  PORTAL rows are not direct emitter slots."""
  kind = np.asarray(lights.kind, np.int64)
  camera, ambient, portal = (
    kind == int(LightKind.CAMERA),
    kind == int(LightKind.AMBIENT),
    kind == int(LightKind.PORTAL),
  )
  non_emitter = camera | ambient | portal
  radiance = np.asarray(lights.radiance, np.float64).reshape(-1, 3)
  head = GpuHeadlight(active=True, color=_rgb_sum(radiance[camera])) if np.any(camera) else GpuHeadlight(active=False)
  if np.any(portal):
    px = np.asarray(lights.xform[portal], np.float32)
    pw = np.asarray(lights.width[portal], np.float32)
    ph = np.asarray(lights.height[portal], np.float32)
    host_portals = HostPortals(
      center=np.ascontiguousarray(px[:, :, 3]),
      axis_x=np.ascontiguousarray(px[:, :, 0]),
      axis_y=np.ascontiguousarray(px[:, :, 1]),
      normal=np.ascontiguousarray(-px[:, :, 2]),
      half=np.ascontiguousarray(np.stack([0.5 * pw, 0.5 * ph], axis=1)),
    )
  else:
    host_portals = HostPortals.empty()
  emitters = lights.take(np.flatnonzero(~non_emitter)) if np.any(non_emitter) else lights
  return emitters, DisplayLights(headlight=head, ambient=_rgb_sum(radiance[ambient]), portals=host_portals)


def _rgb_sum(rows: Rows[np.float64, 3]) -> tuple[float, float, float]:
  """The sum of (n, 3) rgb rows (zeros for none)."""
  r, g, b = (float(v) for v in rows.sum(axis=0))
  return r, g, b


def with_suns(info: LightInfo, suns: EnvSuns) -> LightInfo:
  """`info` with the environment suns shaded after its lights: shadowed directional lights with
  a disc (`EnvSuns.angle`)."""
  if not len(suns):
    return info
  return dataclasses.replace(info, sun_disc=info.sun_disc or bool(np.any(suns.angle > 0.0)))


def ies_lights(lights: DerivedLights) -> IesLights:
  """The lights' IES profiles: each distinct profile once (`ies_profile.profile`, cached per
  process), one instance per distinct (profile, angle scale), each light's instance."""
  grid_of: dict[str, int] = {}
  instance_of: dict[tuple[int, float], int] = {}
  grids: list[ies_profile.IesGrid] = []
  instances: list[tuple[int, float]] = []
  profile = np.full(len(lights), -1, np.int32)
  scales = np.asarray(lights.ies_angle_scale, np.float32).tolist()
  for i, text in enumerate(lights.ies.tolist()):
    if not text:
      continue
    if text not in grid_of:
      grid_of[text] = len(grids)
      grids.append(ies_profile.profile(text))
    key = (grid_of[text], float(scales[i]))
    if key not in instance_of:
      instance_of[key] = len(instances)
      instances.append(key)
    profile[i] = instance_of[key]
  return IesLights(grids=tuple(grids), instances=tuple(instances), light_profile=profile)


# Light slot -> Warp dtype of its table.
DTYPES: Final = {
  "light.type": int,
  "light.cast_shadow": bool,
  "light.active": bool,
  "light.color": wp.vec3,
  "light.cutoff": float,
  "light.strength": float,
  "light.range": float,
  "light.radius": float,
  "light.pos": wp.vec3,
  "light.dir": wp.vec3,
  "light.axis": wp.vec3,
  "light.shape": int,
  "light.size": wp.vec2,
  "light.cone_inner": float,
}


def report_lights(lights: DerivedLights, report: LoadReport) -> None:
  """Counts the light attributes `light_arrays` does not render."""
  multipliers = (np.asarray(lights.diffuse) != 1.0) | (np.asarray(lights.specular) != 1.0)
  for name, mask in (
    ("gpu.light.shaping_focus", np.asarray(lights.focus) > 0.0),
    ("gpu.light.diffuse_specular_multipliers", multipliers),
  ):
    report_mask(report.drop, name, mask, example=lambda i: lights.paths[i])
