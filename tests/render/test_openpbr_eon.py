"""Rough diffuse (EON) against quadrature, its renderer switch, and the layered lobes."""

import dataclasses
import math

import numpy as np
import numpy.typing as npt
import pytest
import warp as wp
from conftest import render_host, required, traversal_device, whole_table
from fixtures.host_worlds import host_renderer

import raywarp as rw
from raywarp.core.kernels.abi import toggles as abi_toggles
from raywarp.core.shade.environment import ibl
from raywarp.core.shade.materials.material import LayeredMaterials, Surface, make_shading_lobes
from raywarp.core.shade.materials.openpbr_lobes import eon_albedo, eon_eval_split, eon_split
from raywarp.settings.openpbr import OpenPBR


@wp.func
def eon_eval(
  # In:
  rho: wp.vec3,
  roughness: float,
  wi: wp.vec3,
  wo: wp.vec3,
) -> wp.vec3:
  """EON BRDF without the incident cosine in the +Z frame, composed as the renderer does
  (`eon_split` once per view, `eon_eval_split` per light); zero roughness is Lambert's."""
  if roughness == 0.0:
    if wi[2] <= 0.0 or wo[2] <= 0.0:
      return wp.vec3(0.0)
    return rho * wp.static(1.0 / wp.pi)
  single, multi = eon_split(rho, roughness, wo[2])
  return eon_eval_split(single, multi, roughness, wi[2], wo[2], wp.dot(wi, wo))


@wp.kernel
def _evaluate(
  # In:
  directions: wp.array1d[wp.vec3],
  view: wp.vec3,
  color: wp.vec3,
  roughness: float,
  # Out:
  values: wp.array1d[wp.vec3],
  reverse: wp.array1d[wp.vec3],
):
  i = wp.tid()
  values[i] = eon_eval(color, roughness, directions[i], view)
  reverse[i] = eon_eval(color, roughness, view, directions[i])


def _integrate(color: tuple[float, float, float], roughness: float, mu: float) -> npt.NDArray[np.float64]:
  """Independent hemisphere quadrature, not the analytic albedo expression."""
  nodes, weights = np.polynomial.legendre.leggauss(64)
  z = (nodes + 1.0) / 2.0
  phi = (np.arange(128) + 0.5) * (2.0 * np.pi / 128)
  radius = np.sqrt(1.0 - z * z)
  directions = np.stack(
    (radius[:, None] * np.cos(phi), radius[:, None] * np.sin(phi), np.broadcast_to(z[:, None], (64, 128))), axis=-1
  ).reshape(-1, 3)
  incoming = wp.array(directions, dtype=wp.vec3, device="cpu")
  values = wp.empty(len(directions), dtype=wp.vec3, device="cpu")
  reverse = wp.empty_like(values)
  wp.launch(
    _evaluate,
    dim=len(directions),
    inputs=[incoming, wp.vec3(math.sqrt(1.0 - mu * mu), 0.0, mu), wp.vec3(*color), roughness],
    outputs=[values, reverse],
    device="cpu",
  )
  actual = values.numpy()
  np.testing.assert_allclose(actual, reverse.numpy(), rtol=2e-6, atol=2e-7)
  assert np.all(np.isfinite(actual)) and np.all(actual >= 0.0)
  return np.sum(actual.reshape(64, 128, 3) * (weights * z)[:, None, None], axis=(0, 1)) * (np.pi / 128)


@pytest.mark.parametrize("roughness,mu", [(0.0, 1.0), (1e-7, 0.01), (0.4, 0.3), (1.0, 0.02), (1.0, 1.0)])
def test_eon_white_furnace_and_reciprocity(roughness: float, mu: float):
  np.testing.assert_allclose(_integrate((1.0, 1.0, 1.0), roughness, mu), 1.0, atol=3e-4)


@pytest.mark.parametrize("mu", [0.02, 0.3, 1.0])
def test_colored_directional_albedo_matches_quadrature(mu: float):
  color = (0.05, 0.4, 0.9)
  integrated = _integrate(color, 0.8, mu)
  analytic = eon_albedo(wp.vec3(*color), 0.8, mu)
  np.testing.assert_allclose(integrated, np.asarray(analytic), atol=2e-4)
  assert np.all(integrated <= np.array(color) + 1e-5)


def test_eon_zero_roughness_and_dark_side():
  color = wp.vec3(0.1, 0.4, 0.9)
  view = wp.vec3(0.0, 0.0, 1.0)
  np.testing.assert_array_equal(np.asarray(eon_eval(color, 0.0, view, view)), np.asarray(color * (1.0 / wp.pi)))
  assert eon_eval(color, 1.0, -view, view) == wp.vec3(0.0)
  assert np.all(np.isfinite(np.asarray(eon_albedo(color, 1.0, 0.0))))


def _scene(roughness: float, weight: float) -> rw.Scene:
  builder = rw.SceneBuilder()
  material = builder.add_material(
    rw.Material(
      base_color=(0.1, 0.4, 0.8),
      base_weight=weight,
      specular_weight=0.0,
      extras=rw.scene.OpenPbrExtras(base_diffuse_roughness=roughness),
    )
  )
  builder.add_instance("box", size=(2.0, 2.0, 0.1), material=material)
  builder.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=10.0, angle=0.0))
  return builder.build()


def _render(roughness: float, weight: float, mode: OpenPBR) -> rw.Renderer[None]:
  return render_host(
    _scene(roughness, weight),
    (0.0, 0.0, 2.0),
    fovy=0.1,
    res=2,
    settings={"openpbr": mode, "shadows.enabled": False, "lighting.camera_light": False},
  )


def test_forced_diffuse_roughness_of_zero_changes_nothing():
  off = _render(0.0, 1.0, OpenPBR(diffuse_roughness=False))
  forced = _render(0.0, 1.0, OpenPBR(diffuse_roughness=True))
  assert forced.features.diffuse_roughness
  np.testing.assert_array_equal(required(off.outputs.hdr).numpy(), required(forced.outputs.hdr).numpy())


def test_diffuse_layer_weight_is_outside_nonlinear_eon():
  full = _render(1.0, 1.0, OpenPBR())
  half = _render(1.0, 0.5, OpenPBR())
  assert full.features.diffuse_roughness and half.features.diffuse_roughness
  np.testing.assert_allclose(
    required(half.outputs.hdr).numpy()[..., :3], required(full.outputs.hdr).numpy()[..., :3] * 0.5, rtol=2e-5, atol=1e-6
  )


def test_declared_zero_to_rough_change_is_world_local():
  r = _two_worlds(_scene(0.0, 1.0))
  r.render()
  before = required(r.outputs.hdr).numpy().copy()
  r.per_world["material.base_diffuse_roughness"].assign(np.array([[0.0], [1.0]], np.float32))
  r.render()
  after = required(r.outputs.hdr).numpy()
  np.testing.assert_array_equal(after[0], before[0])
  assert np.max(np.abs(after[1, ..., :3] - before[1, ..., :3])) > 0.05


def _two_worlds(scene: rw.Scene, **settings: object) -> rw.Renderer[None]:
  """Two worlds with their own diffuse roughness, 2 m above the box."""
  return host_renderer(
    scene,
    (0.0, 0.0, 2.0),
    fovy=0.1,
    res=2,
    nworld=2,
    device="cuda:0" if settings else "cpu",
    per_world=rw.PerWorld(material=["base_diffuse_roughness"]),
    settings={"lighting.camera_light": False, "shadows.enabled": False, **settings},
  )


def test_diffuse_roughness_of_a_transmissive_material_is_reported_and_ignored():
  """A material that mixes diffuse and transmission stays Lambertian, authored or declared, and says
  so."""
  builder = rw.SceneBuilder()
  rough = builder.add_material(rw.Material(extras=rw.scene.OpenPbrExtras(base_diffuse_roughness=1.0), transmission_weight=0.5))
  builder.add_instance("box", size=(1.0, 1.0, 0.1), material=rough)
  assert rw.upload(builder.build(), "cpu").report.dropped["gpu.material.base_diffuse_roughness(transmission fallback)"] == 1

  builder = rw.SceneBuilder()
  smooth = builder.add_material(rw.Material(transmission_weight=0.5))
  builder.add_instance("box", size=(2.0, 2.0, 0.1), material=smooth)
  builder.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=10.0, angle=0.0))
  r = _two_worlds(builder.build())
  assert r.scene.report.dropped["gpu.material.base_diffuse_roughness(declared on transmission fallback)"] == 1
  r.render()
  before = required(r.outputs.hdr).numpy().copy()
  whole_table(r.per_world["material.base_diffuse_roughness"]).fill_(1.0)
  r.render()
  np.testing.assert_array_equal(required(r.outputs.hdr).numpy(), before)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graph replay")
@pytest.mark.parametrize("backend", ["software", "optix"])
def test_live_roughness_replays_without_rebinding(backend):
  traversal_device(backend)  # skips without OptiX
  r = _two_worlds(_scene(0.0, 1.0), **{"performance.traversal": backend})
  captured = r.capture(seed=31)
  before = required(r.outputs.hdr).numpy().copy()
  whole_table(r.per_world["material.base_diffuse_roughness"]).assign(np.array([[0.0], [1.0]], np.float32))
  captured.launch()
  replay = required(r.outputs.hdr).numpy().copy()
  np.testing.assert_array_equal(replay[0], before[0])
  assert np.max(np.abs(replay[1, ..., :3] - before[1, ..., :3])) > 0.05
  r.render(seed=31)
  np.testing.assert_array_equal(required(r.outputs.hdr).numpy(), replay)


_diffuse_lobes = make_shading_lobes(clearcoat=False, specular_layers=True, diffuse_roughness=True)


@wp.kernel
def _no_diffuse_substrate(
  # Model:
  dfg: wp.Texture2D,
  # In:
  metallic: float,
  specular_only: bool,
  # Out:
  result: wp.array1d[wp.vec4],
):
  surface = Surface()
  surface.base_color = wp.vec3(0.5)
  surface.perceptual_roughness = 0.5
  surface.reflectance = 0.5
  surface.metallic = metallic
  surface.specular_only = specular_only
  surface.alpha = 0.0  # opacity 1 - t of a fully transmissive layer
  surface.diffuse_roughness = 1.0
  surface.diffuse_base_weight = 1.0
  lobes = _diffuse_lobes(dfg, surface, 0.5)
  w = lobes.diffuse_single + lobes.diffuse_multi
  result[0] = wp.vec4(w[0], w[1], w[2], lobes.diffuse_roughness)


@pytest.mark.parametrize(("metallic", "specular_only", "roughness"), [(1.0, False, 0.0), (0.0, True, 1.0)])
def test_no_diffuse_substrate_has_no_eon_lobe(metallic, specular_only, roughness):
  # A metal has no EON lobe; a fully transmissive layer (opacity 0) keeps its lobe weighted by its
  # opacity 1 - t (OpenPBR's diffuse / transmission mix): zero weight.
  device = wp.get_device("cpu")
  result = wp.empty(1, dtype=wp.vec4, device=device)
  wp.launch(
    _no_diffuse_substrate,
    dim=1,
    inputs=[ibl.dfg_texture(device), metallic, specular_only],
    outputs=[result],
    device=device,
  )
  np.testing.assert_array_equal(result.numpy(), np.array([[0.0, 0.0, 0.0, roughness]], np.float32))


_full_lobes = make_shading_lobes(
  clearcoat=True,
  specular_layers=True,
  specular_weight=True,
  fuzz=True,
  specular_anisotropy=True,
  coat_layer=True,
  diffuse_roughness=False,
)


@wp.kernel
def _probe_metal_mix(
  dfg: wp.Texture2D,
  metallics: wp.array[float],
  spec_weight: float,
  reflectance: float,
  out_diffuse: wp.array[wp.vec3],
  out_f0: wp.array[wp.vec3],
  out_f90: wp.array[wp.vec3],
  out_ec: wp.array[wp.vec3],
  out_spec: wp.array[wp.vec3],
):
  i = wp.tid()
  s = Surface()
  s.bits = abi_toggles.CLASS_MATERIALS | abi_toggles.CLASS_COAT | abi_toggles.CLASS_LAYERS
  s.bits2 = abi_toggles.MAT_SPECULAR_WEIGHT
  s.base_color = wp.vec3(0.95, 0.75, 0.35)
  s.perceptual_roughness = 0.5
  s.reflectance = reflectance
  s.specular_weight = spec_weight
  s.metallic = metallics[i]
  s.f90 = wp.vec3(1.0)
  s.alpha = 1.0
  s.diffuse_base_weight = 1.0
  s.coat_nov = 0.2
  lobes = _full_lobes(dfg, s, 0.2)
  out_diffuse[i] = lobes.diffuse_color
  out_f0[i] = lobes.f0
  out_f90[i] = lobes.f90
  out_ec[i] = lobes.energy_comp
  out_spec[i] = wp.cw_mul(lobes.spec_albedo, lobes.energy_comp)


@pytest.mark.parametrize("spec_weight", [0.0, 0.5, 1.0])
def test_metal_mix_fresnel_energy_conservation_and_continuity(spec_weight: float):
  """Metallic -> 1 is continuous, and the specular albedo of a metal scales with its specular
  weight."""
  device = wp.get_device("cpu")
  ms = wp.array([0.0, 0.5, 0.999, 1.0], dtype=float, device=device)
  diff = wp.empty(4, dtype=wp.vec3, device=device)
  f0 = wp.empty(4, dtype=wp.vec3, device=device)
  f90 = wp.empty(4, dtype=wp.vec3, device=device)
  ec = wp.empty(4, dtype=wp.vec3, device=device)
  spec = wp.empty(4, dtype=wp.vec3, device=device)
  reflectance = 0.5 * math.sqrt(spec_weight)
  wp.launch(
    _probe_metal_mix,
    dim=4,
    inputs=[ibl.dfg_texture(device), ms, spec_weight, reflectance],
    outputs=[diff, f0, f90, ec, spec],
    device=device,
  )
  diff_np, f0_np, f90_np, ec_np, spec_np = diff.numpy(), f0.numpy(), f90.numpy(), ec.numpy(), spec.numpy()
  base = np.array([0.95, 0.75, 0.35], np.float32)
  # Continuity as metallic -> 1.0 across diffuse, f0, f90, and compensated specular albedo.
  np.testing.assert_allclose(diff_np[2], diff_np[3], atol=2e-3)
  np.testing.assert_allclose(f0_np[2], f0_np[3], atol=2e-3)
  np.testing.assert_allclose(f90_np[2], f90_np[3], atol=2e-3)
  np.testing.assert_allclose(spec_np[2], spec_np[3], atol=2e-3)
  if spec_weight > 0.0:
    np.testing.assert_allclose(ec_np[2], ec_np[3], atol=2e-3)
  # Pure metal: zero diffuse, f0 = base_color * spec_weight, energy_comp >= 1.
  np.testing.assert_allclose(diff_np[3], 0.0, atol=1e-6)
  np.testing.assert_allclose(f0_np[3], base * spec_weight, atol=1e-6)
  assert (ec_np[3] >= 1.0).all()
  # At spec_weight = 0 (index match), dielectric Fresnel is 0 -> diffuse = 0.5 * base.
  if spec_weight == 0.0:
    np.testing.assert_allclose(diff_np[1], 0.5 * base, atol=1e-5)
    np.testing.assert_allclose(spec_np, 0.0, atol=1e-6)


def test_layered_lobes_regressions():
  """Wrap without fuzz, coat darkening by the coat's own angle, wider light sources on anisotropic
  highlights, a light opposite the view, the light left under a coat, and the coverage of a coat."""
  from raywarp.core.kernels import layer, lighting
  from raywarp.core.kernels.abi import rays
  from raywarp.core.kernels.abi.structs import EnvironmentArrays
  from raywarp.core.shade.lights import area as area_lights
  from raywarp.core.shade.lights import sources as light_sources
  from raywarp.core.shade.materials.material import Lobes

  features = dataclasses.replace(
    _render(0.0, 1.0, OpenPBR()).features,
    specular_anisotropy=True,
    clearcoat=True,
    specular_weight=True,
    fuzz=True,
    coat_layer=True,
    transparency=True,
    transmissive=True,
  )
  spec_eval = lighting._make_specular(features)
  bsdf_eval = lighting.make_bsdf_eval(features)
  cov_fn = layer.make_coverage(features, fold=False)

  @wp.kernel(module="unique")
  def _check(geo: rays.SoftwareGeometry, env: EnvironmentArrays, out: wp.array[float]):
    dfg = env.dfg_lut
    s = Surface()
    s.bits = abi_toggles.CLASS_MATERIALS | abi_toggles.CLASS_COAT | abi_toggles.CLASS_LAYERS
    s.bits2 = abi_toggles.MAT_SPECULAR_WEIGHT | abi_toggles.LAYER_FUZZ
    s.base_color = wp.vec3(0.8)
    s.perceptual_roughness = 0.4
    s.reflectance = 0.5
    s.specular_weight = 1.0
    s.alpha = 1.0
    s.diffuse_base_weight = 1.0
    s.wrap = 0.6
    s.coat_nov = 0.8
    out[0] = _full_lobes(dfg, s, 0.8).wrap
    s.clearcoat = 1.0
    s.clearcoat_roughness = 0.2
    s.coat_ior = 1.5
    s.coat_darkening = 1.0
    s.coat_openpbr = True
    s.coat_nov = 0.9
    out[1] = _full_lobes(dfg, s, 0.15).coat_darkening[0]
    s.coat_nov = 0.15
    out[2] = _full_lobes(dfg, s, 0.15).coat_darkening[0]

    an = Lobes()
    an.bits = abi_toggles.CLASS_LAYERS
    an.bits2 = abi_toggles.LAYER_ANISOTROPY
    an.f0 = wp.vec3(0.5)
    an.f90 = wp.vec3(1.0)
    an.energy_comp = wp.vec3(1.0)
    an.alpha = 0.1
    an.alpha_t = 0.05
    an.alpha_b = 0.2
    an.anisotropy = 0.75
    n = wp.vec3(0.0, 0.0, 1.0)
    an.tangent = wp.vec3(1.0, 0.0, 0.0)
    an.bitangent = wp.vec3(0.0, 1.0, 0.0)
    out[3] = spec_eval(an, n, 1.0, n, 1.0, n, 1.0, 1.0, 0.0)[0]
    out[4] = spec_eval(an, n, 1.0, n, 1.0, n, 1.0, 1.0, 0.25)[0]  # a wider source

    opposite = bsdf_eval(an, n, n, 1.0, -n, 0.0, wp.vec3(1.0), 0.0)
    an.fuzz_weight = 1.0
    an.fuzz_alpha = 0.25
    an.fuzz_color = wp.vec3(1.0)
    an.fuzz_norm = 1.0
    fr = area_lights.Frame()
    fr.n = n
    fr.view = wp.vec3(1.0, 0.0, 0.0)
    fz = area_lights.fuzz_toward(an, fr, wp.vec3(-1.0, 0.0, 1.0e-7))
    out[5] = opposite[0]
    out[6] = fz[0]

    base = Lobes()
    base.diffuse_color = wp.vec3(0.8)
    base.spec_albedo = wp.vec3(0.05)
    base.energy_comp = wp.vec3(1.0)
    base.coat_nov = 0.5
    base.coat_ior = 1.5
    base.coat_openpbr = True
    out[7] = light_sources.lobe_remainder(wp.vec3(1.0), base)[0]
    base.coat = 1.0
    base.coat_albedo = 0.05
    base.coat_color = wp.vec3(0.4, 0.4, 0.4)
    out[8] = light_sources.lobe_remainder(wp.vec3(1.0), base)[0]

    s.bits2 = abi_toggles.MAT_SPECULAR_WEIGHT
    s.perceptual_roughness = 0.2
    s.f90 = wp.vec3(1.0)
    s.alpha = 0.0
    s.specular_only = True
    s.clearcoat_roughness = 0.1
    s.coat_nov = 0.5
    direction = wp.vec3(0.0, 0.8660254, -0.5)
    out[9] = cov_fn(geo, env, s, n, direction, rays.Hit()).reflected
    s.specular_weight = 0.0
    s.clearcoat = 0.0
    out[10] = cov_fn(geo, env, s, n, direction, rays.Hit()).reflected

  env = EnvironmentArrays()
  env.dfg_lut = ibl.dfg_texture(wp.get_device("cpu"))
  out = wp.zeros(11, dtype=float, device="cpu")
  wp.launch(_check, dim=1, inputs=[rays.SoftwareGeometry(), env], outputs=[out], device="cpu")
  v = out.numpy()
  assert v[0] == pytest.approx(0.6)
  assert v[1] != pytest.approx(v[2])
  assert 0.0 < v[4] < v[3]
  assert np.isfinite(v[5:7]).all()
  assert v[8] < v[7]
  assert v[9] > v[10] + 0.05


def test_flex_layered_lobes_render():
  """Cloth evaluates coat, fuzz, wrap and anisotropy."""
  from raywarp.core.kernels.abi import rays
  from raywarp.core.kernels.generic import concrete
  from raywarp.core.pipeline.gpu_scene.deformables import Deformables, Part
  from raywarp.core.shade.materials.flex import make_flex_surface
  from raywarp.core.trace import frame_structs
  from raywarp.scene.model.types import MaterialId

  b = rw.SceneBuilder()
  mat = rw.Material(
    base_color=(0.3, 0.4, 0.5),
    specular_weight=0.5,
    coat_weight=0.8,
    coat_roughness=0.2,
    coat_ior=1.5,
    extras=rw.scene.OpenPbrExtras(
      fuzz_weight=0.7,
      fuzz_color=(0.9, 0.8, 0.7),
      fuzz_roughness=0.4,
      specular_roughness_anisotropy=0.6,
    ),
    ext=rw.scene.RaywarpExt(wrap=0.45),
  )
  b.add_material(mat)
  b.add_instance("box", size=(0.1, 0.1, 0.1), xform=np.c_[np.eye(3), [10.0, 10.0, -10.0]], material=MaterialId(0))
  scene = rw.upload(b.build(), "cpu")
  verts = np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0]], np.float32)
  faces = np.array([[0, 1, 2]], np.int32)
  part = Part(dim=2, vertadr=0, vertnum=3, radius=0.0, rgba=(1.0, 1.0, 1.0, 1.0), material=MaterialId(0), faces=faces)
  scene = dataclasses.replace(scene, deformables=Deformables.create([part], verts, device=wp.get_device("cpu")))
  r = rw.Renderer(
    scene,
    nworld=1,
    cameras=[rw.CameraSpec(fovy=20.0)],
    resolution=(4, 4),
    settings=rw.RenderSettings(
      outputs=rw.Outputs.of("hdr"),
      gi=rw.settings.GI(enabled=False),
      environment=rw.settings.Environment(enabled=False),
      lighting=rw.settings.Lights(camera_light=False),
      shadows=rw.settings.Shadows(enabled=False),
      performance=rw.settings.Performance(traversal="software"),
    ),
  )
  try:
    ctx = r.context()
    f = dataclasses.replace(r.features, flex_materials=True, textures=False)
    flex_fn = make_flex_surface(f)

    @wp.kernel(module="unique")
    @concrete(geo=rays.software_geometry_type(live_uv=False), mats=LayeredMaterials)
    def _eval_flex(geo: rays.SoftwareFields, mats: LayeredMaterials, out: wp.array[float]):
      hit = rays.Hit()
      hit.mesh_id = 0
      hit.normal = wp.vec3(0.0, 0.0, 1.0)
      surface, _n = flex_fn(geo, mats, 0, hit, wp.vec3(0.0), wp.vec3(0.0, 0.0, -1.0), 0.0)
      out[0] = surface.clearcoat
      out[1] = surface.clearcoat_roughness
      out[2] = surface.fuzz_weight
      out[3] = surface.wrap
      out[4] = surface.anisotropy

    frame = r.debug.frame()
    geo = frame_structs.geometry(ctx, frame)
    fp = rays.FlexPart()
    fp.rgba, fp.material, fp.uvadr = wp.vec4(1.0, 1.0, 1.0, 1.0), 0, -1
    geo.flex_part = wp.array([fp], dtype=rays.FlexPart, device="cpu")
    out = wp.zeros(5, dtype=float, device="cpu")
    wp.launch(_eval_flex, dim=1, inputs=[geo, frame_structs.materials(ctx, frame)], outputs=[out], device="cpu")
    v = out.numpy()
  finally:
    r.close()
  assert v[0] == pytest.approx(0.8, abs=0.01)
  assert v[1] == pytest.approx(0.2, abs=0.01)
  assert v[2] == pytest.approx(0.7, abs=0.01)
  assert v[3] == pytest.approx(0.45, abs=0.01)
  assert v[4] == pytest.approx(0.6, abs=0.01)
