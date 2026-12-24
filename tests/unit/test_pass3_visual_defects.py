"""Targeted regression tests for Pass-3 visual defect fixes (P0-2, P0-3, P0-9, P1-3)."""

from __future__ import annotations

import math

import numpy as np
import pytest
import warp as wp
from pxr import Sdf, Usd, UsdGeom, UsdShade

import raywarp as rw
from raywarp.core.kernels import ambient, reflections, wf_common, wf_gi
from raywarp.core.kernels.abi.structs import EnvironmentArrays, Params
from raywarp.core.shade.environment import envmap
from raywarp.core.shade.lights import flood as light_flood
from raywarp.core.shade.lights import grid as light_grid
from raywarp.core.shade.lights import punctual
from raywarp.core.shade.lights.punctual import Light, Lights
from raywarp.core.shade.materials.material import Lobes
from raywarp.core.trace import frame_structs
from raywarp.formats.usd.materials.mdl.converter import ERROR as MDL_ERROR

CPU = wp.get_device("cpu")


# ---------------------------------------------------------------------------
# P0-2: Capped diffuse-overflow remainder shadowed behind solid walls +
# light-grid conservative spot/cosine cone culling.
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("max_exact", [None, 2])
def test_p0_2_capped_overflow_lights_do_not_bleed_through_solid_wall(max_exact: int | None) -> None:
  """6 bright lights behind a wall leave its other side black, also those above
  `lighting.max_exact`, which have no shadow ray of their own."""
  b = rw.SceneBuilder()
  white = b.add_material(rw.Material(base_color=(0.9, 0.9, 0.9), base_metalness=0.0, specular_roughness=1.0))
  b.add_instance("box", size=(4.0, 4.0, 0.05), material=white, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b.add_instance("box", size=(40.0, 40.0, 0.05), material=white, xform=np.c_[np.eye(3), [0.0, 0.0, 2.0]])
  for i in range(6):
    at = np.c_[np.eye(3), [-1.25 + 0.5 * i, 0.0, 4.0]]
    b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=500.0, radius=0.0, color=(0.0, 1.0, 1.0), xform=at))
  settings = rw.RenderSettings().replace(
    {
      "outputs": rw.Outputs.of("hdr"),
      "performance.traversal": "software",
      "environment.enabled": False,
      "gi.enabled": False,
      "lighting.camera_light": False,
      "lighting.light_grid": False,
      "lighting.max_exact": max_exact,
    }
  )
  gpu = rw.upload(b.build(), device="cpu")
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(8, 8), settings=settings) as r:
    r.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r.render()
    assert r.outputs.hdr is not None
    np.testing.assert_array_equal(r.outputs.hdr.numpy()[..., :3], 0.0)


def test_p0_2_light_grid_drops_strictly_out_of_cone_spot_and_cosine_pairs() -> None:
  """`light_grid._pairs` excludes cells strictly outside a spotlight cone or behind a cosine
  emitter's horizon (with bounding-sphere + emitter margin), while keeping in-cone cells."""
  spot = Light()
  spot.type = punctual.LIGHT_SPOT
  spot.pos = wp.vec3(0.5, 0.5, 5.0)
  spot.dir = wp.vec3(0.0, 0.0, -1.0)
  spot.cos_outer = math.cos(math.radians(20.0))
  spot.cos_inner = math.cos(math.radians(10.0))
  spot.intensity = 100.0
  spot.color = wp.vec3(1.0)
  spot.range = math.inf
  spot.attenuation = wp.vec3(1.0, 0.0, 0.0)

  cos_l = Light()
  cos_l.type = punctual.LIGHT_COSINE
  cos_l.pos = wp.vec3(0.5, 0.5, 0.0)
  cos_l.dir = wp.vec3(0.0, 0.0, 1.0)
  cos_l.cos_outer = punctual.NO_CONE
  cos_l.intensity = 100.0
  cos_l.color = wp.vec3(1.0)
  cos_l.range = math.inf
  cos_l.attenuation = wp.vec3(1.0, 0.0, 0.0)

  lit = Lights()
  lit.lights = wp.array([spot, cos_l], dtype=Light, device=CPU).reshape((1, 2))
  lit.nlight = 2
  # Cells along +z: z in [-5,-4] (behind cosine, inside spot), [6,7] (behind spot, ahead of cosine).
  # Plus cell at x in [5, 6], z in [4, 5] (strictly outside 20 deg spot cone).
  # Use a 6x1x12 grid with lo=(0, 0, -5), cell=1.0 -> dims=[6, 1, 12] (72 cells).
  dims = [6, 1, 12]
  ncell = 6 * 1 * 12
  mask = np.zeros((ncell, 2), dtype=bool)
  c_in_spot = 0 + 0 * 6 + 1 * 6  # (0, 0, 1) -> centre (0.5, 0.5, -3.5): inside spot, behind cosine
  c_out_spot = 5 + 0 * 6 + 9 * 6  # (5, 0, 9) -> centre (5.5, 0.5, 4.5): outside 20 deg spot cone, ahead of cosine
  c_behind_spot = 0 + 0 * 6 + 11 * 6  # (0, 0, 11) -> centre (0.5, 0.5, 6.5): behind spot, ahead of cosine
  for c in (c_in_spot, c_out_spot, c_behind_spot):
    mask[c, :] = True

  pairs = light_grid._pairs(mask, lit, lo=np.array((0.0, 0.0, -5.0), dtype=np.float64), cell=1.0, dims=dims)
  kept = set(zip(pairs.cells.tolist(), pairs.ids.tolist(), strict=True))
  assert (c_in_spot, 0) in kept
  assert (c_out_spot, 0) not in kept
  assert (c_behind_spot, 0) not in kept
  assert (c_in_spot, 1) not in kept
  assert (c_out_spot, 1) in kept
  assert (c_behind_spot, 1) in kept


def test_p0_2_grid_emit_skips_strictly_out_of_cone_spot_lattice_points() -> None:
  """`wf_gi.make_grid_emit` emits zero occlusion rays for lattice points strictly outside a
  punctual spotlight cone (with half-cell angular margin) and emits rays inside the cone."""
  spot = Light()
  spot.active = True
  spot.type = punctual.LIGHT_SPOT
  spot.shape = 0
  spot.pos = wp.vec3(0.0, 0.0, 0.0)
  spot.dir = wp.vec3(0.0, 0.0, -1.0)
  spot.cos_outer = math.cos(math.radians(20.0))
  spot.cos_inner = math.cos(math.radians(10.0))
  spot.range = 0.0

  lit = Lights()
  lit.lights = wp.array([spot], dtype=Light, device=CPU).reshape((1, 1))
  lit.nlight = 1

  g = light_flood.Pass()
  g.origin = wp.vec3(0.0, 0.0, -5.0)
  g.cell = 1.0
  # Spacing = 0.5*cell = 0.5. dims=(10,1,12): q=0 -> (0,0,-5) in cone; q=9 -> (4.5,0,-5) out.
  g.dims = wp.vec3i(10, 1, 12)
  g.light0 = 0
  g.nchunk = 1
  g.pairs = wp.array([0, 9], dtype=wp.int32, device=CPU)

  sq = wf_common.ShadowBatch()
  sq.capacity = 8
  sq.count = wp.zeros(1, dtype=wp.int32, device=CPU)
  sq.ray0 = wp.zeros(8, dtype=wp.vec4, device=CPU)
  sq.weight = wp.zeros(8, dtype=wp.vec3, device=CPU)
  sq.meta = wp.zeros(8, dtype=wp.vec3i, device=CPU)
  sq.shadow_aov = wp.zeros(2, dtype=float, device=CPU)

  wp.launch(wf_gi.make_grid_emit(), dim=2, inputs=[lit, g, 0], outputs=[sq], device=CPU)
  assert int(sq.count.numpy()[0]) == 1
  assert int(sq.meta.numpy()[0, 1]) == 0


# ---------------------------------------------------------------------------
# P0-3: Rough honed/wet floor reflection core_share & smooth dielectric fade.
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_core_and_dielectric_weights(
  roughnesses: wp.array[float],
  out_core: wp.array[float],
  out_w: wp.array[float],
) -> None:
  i = wp.tid()
  r = roughnesses[i]
  a = r * r
  share = reflections.core_share(a)
  out_core[i] = share
  p = Params()
  p.rt.glossy = 1
  p.reflection_max_roughness = 0.5
  p.reflection_fade_roughness = 0.25
  p.reflection_min_weight = reflections.MIN_WEIGHT
  lobes = Lobes()
  lobes.perceptual_roughness = r
  lobes.spec_albedo = wp.vec3(0.04)  # dielectric wet floor at normal incidence
  lobes.energy_comp = wp.vec3(1.0)
  out_w[i] = reflections.shown_weight(p, lobes, share)


def test_p0_3_rough_floor_reflection_core_and_dielectric_cutoff() -> None:
  """Tighter `CORE_SLOPE` keeps smooth mirrors (>0.99) and puddles crisp while suppressing sharp
  mirror cutouts on rough honed/wet floors (r=0.20..0.35), and lower `MIN_WEIGHT` prevents a
  premature binary cutoff cliff on dielectric wet puddles (F0=0.04)."""
  rs = np.array([0.05, 0.08, 0.15, 0.20, 0.25, 0.30], dtype=np.float32)
  out_core = wp.empty(len(rs), dtype=float, device=CPU)
  out_w = wp.empty(len(rs), dtype=float, device=CPU)
  wp.launch(
    _eval_core_and_dielectric_weights,
    dim=len(rs),
    inputs=[wp.array(rs, dtype=float, device=CPU)],
    outputs=[out_core, out_w],
    device=CPU,
  )
  c = out_core.numpy()
  w = out_w.numpy()
  assert c[0] > 0.99  # r=0.05 mirror stays >99%
  assert c[1] > 0.90  # r=0.08 puddle stays crisp
  assert c[3] < 0.35  # r=0.20 honed floor blends mostly to prefiltered IBL
  assert c[4] < 0.20  # r=0.25 brushed metal / rough floor
  assert c[5] < 0.10  # r=0.30 rough floor
  # Dielectric wet floor (F0=0.04) at r=0.20 (core~0.30) must stay smoothly non-zero
  # (previously snapped to 0.0 with MIN_WEIGHT=0.02).
  assert w[3] > 0.25
  assert w[4] > 0.08


# ---------------------------------------------------------------------------
# P0-9: Expanded MDL fallback inputs salvage OmniGlass / OmniSurface shaders
# instead of emitting #FF00FF magenta, while preserving baker.ERROR for empty
# broken MDL shaders.
# ---------------------------------------------------------------------------


def _bind_broken_mdl(stage: Usd.Stage, path: str, mdl_name: str, inputs: dict[str, tuple[Sdf.ValueTypeName, object]]) -> None:
  mesh = UsdGeom.Mesh.Define(stage, f"{path}_mesh")
  mesh.CreatePointsAttr([(-1, -1, 0), (1, -1, 0), (1, 1, 0), (-1, 1, 0)])
  mesh.CreateFaceVertexCountsAttr([4])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])
  mat = UsdShade.Material.Define(stage, path)
  sh = UsdShade.Shader.Define(stage, f"{path}/Shader")
  sh.SetSourceAsset(Sdf.AssetPath(mdl_name), "mdl")
  sh.SetSourceAssetSubIdentifier("MissingMat", "mdl")
  for name, (vtype, val) in inputs.items():
    sh.CreateInput(name, vtype).Set(val)
  mat.CreateSurfaceOutput("mdl").ConnectToSource(sh.ConnectableAPI(), "out")
  UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)


def test_p0_9_broken_mdl_returns_visible_magenta_error_without_silent_guess(tmp_path) -> None:
  """Failed MDL shaders (whether or not inputs are authored) visibly return `#FF00FF`
  `baker.ERROR` instead of silently masking broken compiles with scraped parameter guesses."""
  stage_path = tmp_path / "mdl_fallback_p0_9.usda"
  stage = Usd.Stage.CreateNew(str(stage_path))
  _bind_broken_mdl(
    stage,
    "/Looks/CanisterGlass",
    "MissingOmniGlass.mdl",
    {
      "glass_color": (Sdf.ValueTypeNames.Color3f, (0.85, 0.92, 0.90)),
      "frosting_roughness": (Sdf.ValueTypeNames.Float, 0.08),
      "glass_ior": (Sdf.ValueTypeNames.Float, 1.52),
      "thin_walled": (Sdf.ValueTypeNames.Bool, True),
    },
  )
  _bind_broken_mdl(
    stage,
    "/Looks/BrushedSurface",
    "MissingOmniSurface.mdl",
    {
      "diffuse_reflection_color": (Sdf.ValueTypeNames.Color3f, (0.3, 0.35, 0.4)),
      "specular_reflection_roughness": (Sdf.ValueTypeNames.Float, 0.25),
      "metalness": (Sdf.ValueTypeNames.Float, 0.9),
    },
  )
  _bind_broken_mdl(stage, "/Looks/EmptyBroken", "Nowhere.mdl", {})
  stage.GetRootLayer().Save()

  builder = rw.formats.usd.read(stage_path)
  mats = {m.name: m for m in builder._materials}

  assert mats["/Looks/CanisterGlass"].base_color == MDL_ERROR.base_color
  assert mats["/Looks/BrushedSurface"].base_color == MDL_ERROR.base_color
  assert mats["/Looks/EmptyBroken"].base_color == MDL_ERROR.base_color
  assert "material.mdl_fallback_inputs" not in builder.report.approximated


# ---------------------------------------------------------------------------
# P1-3: Directional GI sky separation prevents spurious white wash on rough
# metals while staying exact on uniform white furnaces and closed rooms.
# ---------------------------------------------------------------------------


@wp.kernel
def _eval_gi_bounce(
  env: EnvironmentArrays,
  normals: wp.array[wp.vec3],
  probes: wp.array[wp.vec4],
  out: wp.array[wp.vec3],
) -> None:
  i = wp.tid()
  out[i] = ambient.gi_bounce_radiance(env, 0, normals[i], probes[i])


@wp.kernel
def _eval_sh9_one(env: EnvironmentArrays, n: wp.vec3, out: wp.array[wp.vec3]) -> None:
  out[0] = envmap.eval_sh9(env.env_maps, 0, n)


def test_p1_3_gi_bounce_radiance_directional_vs_uniform_furnace() -> None:
  """`ambient.gi_bounce_radiance` reduces to exact `max(probes - sky_sh * v, 0)` on uniform skies
  (exact white furnace), returns full `probes` in closed rooms (`v == 0`), and removes spurious
  unsubtracted upper-sky diffuse wash on directional upper-sky / dark-lower-hemisphere HDRIs."""
  # 1) Uniform 2.5 sky -> exact match with `max(probes - 2.5 * v, 0)` across all normals & v.
  b_u = rw.SceneBuilder()
  m = b_u.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5))
  b_u.add_instance("plane", size=(4.0, 4.0, 0.1), material=m, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b_u.add_environment(
    rw.scene.EnvironmentLight(
      texture=b_u.add_texture(np.full((16, 32, 3), 2.5, dtype=np.float32), colorspace="linear", wrap=("repeat", "clamp"))
    )
  )
  # 2) Directional sky: bright upper hemisphere (10.0), dark lower hemisphere (0.05).
  sky_dir = np.full((32, 64, 3), 10.0, dtype=np.float32)
  sky_dir[16:, :] = 0.05
  b_d = rw.SceneBuilder()
  m2 = b_d.add_material(rw.Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.5))
  b_d.add_instance("plane", size=(4.0, 4.0, 0.1), material=m2, xform=np.c_[np.eye(3), [0.0, 0.0, 0.0]])
  b_d.add_environment(
    rw.scene.EnvironmentLight(texture=b_d.add_texture(sky_dir, colorspace="linear", wrap=("repeat", "clamp")))
  )

  normals = np.array([[0.0, -1.0, 0.0], [0.0, -0.8, -0.6], [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]], dtype=np.float32)
  probes_u = np.array(
    [[0.4, 0.3, 0.2, 0.0], [1.6, 1.4, 1.2, 0.35], [2.4, 2.2, 2.0, 0.7], [3.0, 2.8, 2.6, 1.0]],
    dtype=np.float32,
  )

  with wp.ScopedDevice("cpu"):
    for b, is_dir in ((b_u, False), (b_d, True)):
      gpu = rw.upload(b.build())
      r = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=35.0)], resolution=(8, 8), settings=rw.RenderSettings())
      try:
        env = frame_structs.environment(r.context(), r.debug.frame(None))
        out = wp.empty(4, dtype=wp.vec3, device=CPU)
        if not is_dir:
          wp.launch(
            _eval_gi_bounce,
            dim=4,
            inputs=[env, wp.array(normals, dtype=wp.vec3, device=CPU), wp.array(probes_u, dtype=wp.vec4, device=CPU)],
            outputs=[out],
            device=CPU,
          )
          expected = np.maximum(probes_u[:, :3] - 2.5 * probes_u[:, 3:4], 0.0)
          np.testing.assert_allclose(out.numpy(), expected, atol=1e-4, rtol=1e-4)
        else:
          # Equator normal (f_up=0.5, f_down=0.5): ground blocks dark lower hemisphere (v=0.5), so
          # probes[0..2] holds ~5.0 of unoccluded upper sky (not 2.5); bounce must be ~0, not ~2.5.
          sh_out = wp.empty(1, dtype=wp.vec3, device=CPU)
          wp.launch(_eval_sh9_one, dim=1, inputs=[env, wp.vec3(0.0, -1.0, 0.0)], outputs=[sh_out], device=CPU)
          sh_eq = float(sh_out.numpy()[0, 0])
          eq_normals = np.tile(np.array([0.0, -1.0, 0.0], dtype=np.float32), (4, 1))
          probes_d = np.array(
            [
              [sh_eq, sh_eq, sh_eq, 0.5],  # equator over dark floor: pure sky, zero bounce
              [sh_eq, sh_eq, sh_eq, 0.0],  # closed room: full bounce preserved
              [sh_eq, sh_eq, sh_eq, 1.0],  # open sky: zero bounce
              [sh_eq + 0.5, sh_eq + 0.5, sh_eq + 0.5, 0.5],  # equator with 0.5 actual bounce
            ],
            dtype=np.float32,
          )
          wp.launch(
            _eval_gi_bounce,
            dim=4,
            inputs=[env, wp.array(eq_normals, dtype=wp.vec3, device=CPU), wp.array(probes_d, dtype=wp.vec4, device=CPU)],
            outputs=[out],
            device=CPU,
          )
          got = out.numpy()[:, 0]
          assert got[0] < 0.1, f"Spurious unsubtracted upper-sky bounce at equator: {got[0]}"
          assert got[1] == pytest.approx(sh_eq, rel=1e-4)  # closed room preserves full probes
          assert got[2] < 1e-4  # open sky -> zero bounce
          assert 0.4 < got[3] < 0.65  # actual 0.5 bounce preserved cleanly
      finally:
        r.close()
