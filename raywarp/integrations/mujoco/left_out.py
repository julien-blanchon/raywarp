"""What MuJoCo's own renderer would draw of a model and raywarp leaves out, in the load report."""

from __future__ import annotations

from typing import TYPE_CHECKING, Final

import mujoco
import numpy as np

if TYPE_CHECKING:
  from collections.abc import Sequence

  from raywarp._base.dims import Mask
  from raywarp.scene.model.report import LoadReport
  from raywarp.scene.model.types import Column

# The geom types MuJoCo mirrors the scene in.
_MIRRORS: Final = (int(mujoco.mjtGeom.mjGEOM_PLANE), int(mujoco.mjtGeom.mjGEOM_BOX))


def report_left_out(
  mjm: mujoco.MjModel, report: LoadReport, *, rendered: Column[np.bool_], groups: Sequence[int], background: bool
) -> None:
  """Drops, in `report`, the mirrors of the `rendered` geoms, the sites, spatial tendons and skins
  of the shown `groups`, and the haze between an infinite plane and the skybox (`background`: it
  is shown)."""

  def drop(name: str, kind: mujoco.mjtObj, which: Mask[int]) -> None:
    """Counts the objects of `which`, naming the first."""
    ids = np.flatnonzero(which)
    if len(ids):
      report.drop(name, mujoco.mj_id2name(mjm, kind, int(ids[0])) or str(ids[0]), len(ids))

  material = np.asarray(mjm.geom_matid)
  mirrors = np.append(mjm.mat_reflectance, 0.0)[material] > 0.0  # -1: no material
  drop(
    "mujoco.material.reflectance(mirror)",
    mujoco.mjtObj.mjOBJ_GEOM,
    rendered & mirrors & np.isin(mjm.geom_type, _MIRRORS),
  )
  drop("mujoco.site", mujoco.mjtObj.mjOBJ_SITE, np.isin(mjm.site_group, groups) & (mjm.site_rgba[:, 3] > 0.0))
  first = np.append(mjm.wrap_type, int(mujoco.mjtWrap.mjWRAP_NONE))[mjm.tendon_adr]
  spatial = first != int(mujoco.mjtWrap.mjWRAP_JOINT)
  drop(
    "mujoco.tendon(spatial)",
    mujoco.mjtObj.mjOBJ_TENDON,
    spatial & np.isin(mjm.tendon_group, groups) & (mjm.tendon_rgba[:, 3] > 0.0),
  )
  drop("mujoco.skin", mujoco.mjtObj.mjOBJ_SKIN, np.isin(mjm.skin_group, groups))
  infinite = (mjm.geom_type == int(mujoco.mjtGeom.mjGEOM_PLANE)) & np.any(mjm.geom_size[:, :2] <= 0.0, axis=1)
  if background and mjm.vis.map.haze > 0.0:
    drop("mujoco.visual.haze", mujoco.mjtObj.mjOBJ_GEOM, rendered & infinite)
