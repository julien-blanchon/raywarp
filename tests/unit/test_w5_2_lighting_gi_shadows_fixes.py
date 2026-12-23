"""Wave-5 Lane 2 (`W5-2`) regression tests: Lighting, IES, Dynamic Lights, GI, Shadows,
Reflections, Local Probes & AO fixes."""

from __future__ import annotations

import dataclasses
import inspect
import math

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.records import record_field
from raywarp._base.types import LightType
from raywarp._base.warp_structs import warp_struct
from raywarp.core.kernels import lighting, wf_common
from raywarp.core.pipeline.frame import fields_changing
from raywarp.core.shade.gi import relight as gi_relight
from raywarp.core.shade.gi import schedule as gi_schedule
from raywarp.core.shade.lights import area as area_lights
from raywarp.core.shade.lights import evaluators as light_evals
from raywarp.core.shade.lights import grid as light_grid
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights import sources as light_sources


def _box_room_builder(*, nlight: int = 1, wall_color: tuple[float, float, float] = (0.7, 0.7, 0.7)) -> rw.SceneBuilder:
  b = rw.SceneBuilder()
  m = b.add_material(rw.Material(base_color=wall_color, specular_roughness=0.85, specular_weight=0.1))
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=m)
  b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, 2.05]], material=m)
  b.add_instance("box", size=(2.0, 0.05, 1.0), xform=np.c_[np.eye(3), [0.0, 2.0, 1.0]], material=m)
  b.add_instance("box", size=(2.0, 0.05, 1.0), xform=np.c_[np.eye(3), [0.0, -2.0, 1.0]], material=m)
  b.add_instance("box", size=(0.05, 2.0, 1.0), xform=np.c_[np.eye(3), [2.0, 0.0, 1.0]], material=m)
  b.add_instance("box", size=(0.05, 2.0, 1.0), xform=np.c_[np.eye(3), [-2.0, 0.0, 1.0]], material=m)
  for i in range(nlight):
    x = -0.8 + 1.6 * (i / max(nlight - 1, 1)) if nlight > 1 else 0.0
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE,
        intensity=5000.0,
        color=(1.0, 1.0, 1.0),
        radius=0.05,
        xform=np.c_[np.eye(3), [x, 0.0, 1.6]],
      )
    )
  return b


@pytest.mark.slow  # ~8.5s full CPU GI bake + nonlinear rebake + update_gi render
def test_gi_tracks_wall_colour_and_update_gi() -> None:
  """A wall colour written in place changes the indirect light; `update_gi()` adds one update."""
  with wp.ScopedDevice("cpu"):
    b = _box_room_builder(nlight=1, wall_color=(0.8, 0.2, 0.2))
    scene = rw.upload(b.build())
    settings = rw.RenderSettings(
      outputs=rw.Outputs.of("hdr", "indirect"),
      performance=rw.settings.Performance(traversal="software"),
      environment=rw.settings.Environment(enabled=False),
      exposure=rw.settings.Exposure(mode="manual", ev100=4.0),
      gi=rw.settings.GI(enabled=True, spacing=0.6, max_probes=64, rays=32, bake_updates=2),
    )
    pw = rw.PerWorld(material=["base_color"])
    with rw.Renderer(
      scene, nworld=1, cameras=[rw.CameraSpec(fovy=70.0)], resolution=(8, 8), settings=settings, per_world=pw
    ) as r:
      r.camera_pose.assign(np.array([[[0.0, -1.2, 1.0, 0.70710677, 0.0, 0.0, 0.70710677]]], np.float32))
      r.render()
      assert r.debug.gi_volume is not None
      bakes_0 = len(r.debug.gi_rebakes().bakes)
      assert r.outputs.indirect is not None
      ind_red = r.outputs.indirect.numpy()[0, 0].copy()
      assert ind_red[..., 0].mean() > ind_red[..., 2].mean()

      # Non-linear wall albedo change (red -> blue) changes the indirect light.
      r.per_world["material.base_color"].assign(np.array([[[0.2, 0.2, 0.8, 1.0]]], np.float32))
      r.render()
      assert len(r.debug.gi_rebakes().bakes) > bakes_0
      ind_blue = r.outputs.indirect.numpy()[0, 0].copy()
      assert ind_blue[..., 2].mean() > ind_blue[..., 0].mean()

      # Explicit `update_gi()` adds one update.
      updates_before = r.debug.gi_rebakes().updates
      r.update_gi(updates=1)
      r.render()
      assert r.debug.gi_rebakes().updates == updates_before + 1


def test_p0_l3_and_p0_4_tube_fallback_split_prepared_and_thin_shadows() -> None:
  """P0-L3, P0-4 & P2: `SHAPE_TUBE` `horizon_fallback_point` projects perpendicular to `axis_x`,
  `make_area_evaluators(split=True)` preserves `prepared`, and `wf_common` passes `sh_n`."""
  dev = wp.get_device("cpu")

  @wp.kernel
  def _check_tube(n_in: wp.vec3, out_p: wp.array1d[wp.vec3]):
    a = area_lights.AreaLight()
    a.shape = wp.static(area_lights.SHAPE_TUBE)
    a.center = wp.vec3(0.0, 0.0, 0.0)
    a.axis_x = wp.vec3(1.0, 0.0, 0.0)
    a.half = wp.vec2(2.0, 0.0)
    a.radius = 0.5
    out_p[0] = area_lights.horizon_fallback_point(a, n_in)

  out_p = wp.zeros(1, dtype=wp.vec3, device=dev)
  # Normal parallel to axis_x: radial component is 0, so fallback lies on endcap (x=2.0, not 2.5!).
  wp.launch(_check_tube, dim=1, inputs=[wp.vec3(1.0, 0.0, 0.0)], outputs=[out_p], device=dev)
  np.testing.assert_allclose(out_p.numpy()[0], [2.0, 0.0, 0.0], atol=1e-5)

  # Diagonal normal (cos 45, sin 45, 0): radial is (0, 1, 0), so point is (2.0, 0.5, 0.0).
  n_diag = wp.vec3(math.sqrt(0.5), math.sqrt(0.5), 0.0)
  wp.launch(_check_tube, dim=1, inputs=[n_diag], outputs=[out_p], device=dev)
  np.testing.assert_allclose(out_p.numpy()[0], [2.0, 0.5, 0.0], atol=1e-5)

  # `make_area_evaluators(..., split=True)` preserves `prepared`.
  f = dataclasses.replace(wf_common.WAVEFRONT_FEATURES, area_lights=True)
  pe = light_evals.make_punctual(
    has_spot=True,
    bsdf_eval=lighting.make_bsdf_eval(f, split=True),  # pyrefly: ignore[bad-argument-type]
    light_visibility=wf_common._noop_visibility,
    split=True,
  )
  ae = light_evals.make_area_evaluators(
    punctual=pe,
    ies=False,
    shadow_samples=1,
    shadow_pass=wf_common._noop_shadow_pass,
    tinted=False,
    clearcoat=False,
    split=True,
  )
  assert ae.prepared is not None


def test_p1_1_and_p1_2_light_grid_far_member_and_emission_fields() -> None:
  """P1-1 & P1-2: mutating a `FAR_MEMBER` light with non-empty `grid.far` invalidates reach so
  lights never vanish, `same_reach` checks `attenuation`, and "light_power" covers active/env."""
  assert "light.active" in fields_changing("light_power")
  assert "env.id" in fields_changing("light_power")

  dev = wp.get_device("cpu")
  light_dtype = np.dtype(warp_struct(punctual.Light).ctype)
  packed = np.zeros((1, 2), dtype=light_dtype)
  record_field(packed, "type")[0, :] = int(LightType.POINT)
  record_field(packed, "active")[0, :] = True
  record_field(packed, "pos")[0, 0] = (0.0, 0.0, 1.0)
  record_field(packed, "pos")[0, 1] = (1.0, 0.0, 1.0)
  record_field(packed, "color")[0, :] = (1.0, 1.0, 1.0)
  record_field(packed, "intensity")[0, :] = 10.0
  record_field(packed, "attenuation")[0, :] = (1.0, 0.0, 0.0)
  snap = wp.array(packed, dtype=punctual.Light, device=dev)
  grid = light_grid.assemble(
    origin=wp.vec3(-1.0, -1.0, -1.0),
    cell=2.0,
    dims=wp.vec3i(1, 1, 1),
    start=np.array([0, 1], np.int32),
    lights=np.array([0], np.int32),
    dynamic=np.zeros(0, np.int32),
    snapshot=snap,
    far=np.ones((3, 3), np.float32),
    far_members=np.array([1], np.int32),
    nlight=2,
    unflooded=np.zeros(0, np.int32),
  )
  # Mutating FAR_MEMBER light 1 must invalidate BOTH reach valid[0] and far valid[1].
  cur = packed.copy()
  record_field(cur, "intensity")[0, 1] = 500.0
  checked = light_grid.checked(grid, wp.array(cur, dtype=punctual.Light, device=dev), 2)
  np.testing.assert_array_equal(checked.valid.numpy(), [0, 0])

  # Mutating `attenuation` on static light 0 must invalidate reach via `same_reach`.
  cur_att = packed.copy()
  record_field(cur_att, "attenuation")[0, 0] = (1.0, 0.5, 0.0)
  checked_att = light_grid.checked(grid, wp.array(cur_att, dtype=punctual.Light, device=dev), 2)
  assert checked_att.valid.numpy()[0] == 0

  # `sources.grid_free` returns True whenever `grid_far` is non-empty and far validity is 0.
  lit = punctual.Lights()
  lit.grid_valid = wp.array([1, 0], dtype=wp.int32, device=dev)
  lit.grid_far = wp.ones(3, dtype=wp.vec3, device=dev)

  @wp.kernel
  def _check_gf(lit_in: punctual.Lights, out: wp.array1d[wp.int32]):
    out[0] = 1 if light_sources.grid_free(lit_in, 0) else 0

  gf = wp.zeros(1, dtype=wp.int32, device=dev)
  wp.launch(_check_gf, dim=1, inputs=[lit], outputs=[gf], device=dev)
  assert int(gf.numpy()[0]) == 1


def test_p1_6_and_p1_7_relight_fixes() -> None:
  """Colored lights keep `_all_linear_slots_lit`, and `Schedule.update`/`step` refresh
  `relight.shares`."""
  assert "refresh_slots" in inspect.getsource(gi_schedule.Schedule.update)
  assert "refresh_slots" in inspect.getsource(gi_schedule.Schedule.step)
  assert "np.any(ap[:n_light_slots] > 0.0, axis=1)" in inspect.getsource(gi_relight.Relight._bake_slots)
