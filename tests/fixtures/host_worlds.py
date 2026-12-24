"""A Renderer of a host scene with several worlds (`conftest.render_host` has one)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from conftest import DOWN, NO_GI, reference_exposure

import raywarp as rw

if TYPE_CHECKING:
  from collections.abc import Mapping


def host_renderer(  # noqa: PLR0913  # keyword-only after the camera pose
  scene: rw.Scene | rw.GpuScene[None],
  eye: tuple[float, float, float],
  quat: tuple[float, float, float, float] = DOWN,
  *,
  fovy: float,
  res: int | tuple[int, int],
  nworld: int = 1,
  device: str = "cpu",
  per_world: rw.PerWorld | None = None,
  settings: Mapping[str, object] | None = None,
) -> rw.Renderer[None]:
  """A Renderer of `scene`, not rendered yet: every world's camera at `eye` / `quat`, HDR output,
  software traversal, no environment, no GI, the reference exposure; `settings` over that."""
  changes = {
    "gi": NO_GI,
    "outputs": rw.Outputs.of("hdr"),
    "environment.enabled": False,
    "performance.traversal": "software",
    **(settings or {}),
  }
  r = rw.Renderer(
    rw.upload(scene, device) if isinstance(scene, rw.Scene) else scene,
    nworld=nworld,
    cameras=[rw.CameraSpec(fovy=fovy)],
    resolution=(res, res) if isinstance(res, int) else res,
    settings=reference_exposure(rw.RenderSettings().replace(**changes), changes),
    per_world=per_world,
  )
  r.camera_pose.assign(np.array([[[*eye, *quat]]] * nworld, np.float32))
  return r
