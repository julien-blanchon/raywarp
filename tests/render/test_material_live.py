"""Unset MuJoCo material fields, and per-world material swaps against scenes made with the other
material."""

import dataclasses
from typing import Literal

import mujoco
import numpy as np
import pytest
import warp as wp
from conftest import required, traversal_device, whole_table
from fixtures.host_worlds import host_renderer

import raywarp as rw
from raywarp._base.types import DEFAULT_MATERIAL_PARAMS
from raywarp.integrations.mujoco import materials as material
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import UV_SET_WORLD, AlphaMode, Slot

_XML = """
  <mujoco>
    <asset>
      <material name="authored" metallic="0.3" roughness="0.6" specular="0.7"/>
      <material name="legacy" shininess="0.8" rgba="0.5 0.5 0.5 1"/>
      <material name="white" rgba="0.9 0.9 0.9 1"/>
    </asset>
    <worldbody>
      <geom name="authored" type="sphere" size="0.1" material="authored"/>
      <geom name="legacy" type="sphere" size="0.1" material="legacy"/>
      <geom name="white" type="sphere" size="0.1" material="white"/>
      <geom name="nomat" type="sphere" size="0.1" rgba="0.1 0.1 0.1 1"/>
      <geom name="floor" type="plane" size="1 1 0.1" material="legacy"/>
    </worldbody>
  </mujoco>
"""


def _resolve(**kwargs):
  """(metallic, roughness, reflectance) per geom: its material's (`m.mat_specular` for the
  reflectance)."""
  mjm = mujoco.MjModel.from_xml_string(_XML)
  mats = material.openpbr_materials(mjm, LoadReport(), **kwargs)
  out = {}
  for g in range(mjm.ngeom):
    mat = int(mjm.geom_matid[g])
    name = mujoco.mj_id2name(mjm, mujoco.mjtObj.mjOBJ_GEOM, g)
    if mat < 0:
      out[name] = DEFAULT_MATERIAL_PARAMS
      continue
    m = mats[mat]
    out[name] = (m.base_metalness, m.specular_roughness, float(mjm.mat_specular[mat]))
  return out


def test_unset_metallic_and_roughness():
  """Unset: metallic 0 and roughness 1 - shininess, or the values the caller gives; authored ones
  stay."""
  r = _resolve()
  np.testing.assert_allclose(r["authored"], (0.3, 0.6, 0.7), rtol=1e-6)
  np.testing.assert_allclose(r["legacy"], (0.0, 0.2, 0.5), rtol=1e-6)
  np.testing.assert_allclose(r["nomat"], (0.0, 0.5, 0.5), rtol=1e-6)
  r = _resolve(unset_metallic=1.0, unset_roughness=0.1)
  np.testing.assert_allclose(r["authored"][:2], (0.3, 0.6), rtol=1e-6)
  np.testing.assert_allclose(r["legacy"][:2], (1.0, 0.1), rtol=1e-6)


def test_unset_values_reach_the_scene():
  import mujoco_warp as mjw

  import raywarp as rw
  import raywarp.integrations.mujoco

  mjm = mujoco.MjModel.from_xml_string(_XML)
  scene = rw.integrations.mujoco.scene(mjm, mjw.put_model(mjm), adapter=rw.integrations.mujoco.Options(unset_roughness=0.25))
  roughness = scene.tables["material.specular_roughness"].numpy()[0]
  np.testing.assert_allclose(roughness[1], 0.25)  # "legacy" leaves roughness unset
  np.testing.assert_allclose(roughness[0], 0.6, rtol=1e-6)  # authored


type UvKind = Literal["set", "transform", "world"]


def _scene(
  kind: UvKind,
  *,
  selected: int,
  mapped_normal: bool = False,
  cutout: bool = False,
  initial_role: bool = True,
  second_uv: bool = True,
) -> rw.Scene:
  builder = rw.SceneBuilder()
  texels = np.zeros((8, 8, 3), np.uint8)
  texels[:4, :4] = (255, 32, 16)
  texels[:4, 4:] = (16, 255, 32)
  texels[4:, :4] = (32, 16, 255)
  texels[4:, 4:] = (255, 255, 255)
  texture = builder.add_texture(texels, colorspace="linear")
  first = rw.scene.TextureRef(texture)
  second = (
    rw.scene.TextureRef(texture, uv_set=1)
    if kind == "set"
    else rw.scene.TextureRef(texture, uv_xform=((0.0, -1.0, 1.0), (1.0, 0.0, 0.0)))
  )
  if kind == "world":
    second = rw.scene.TextureRef(texture, uv_set=UV_SET_WORLD, uv_xform=((0.0, -0.5, 0.5), (0.5, 0.0, 0.5)))
  normal_texture = builder.add_texture(np.full((2, 2, 3), (220, 128, 220), np.uint8), colorspace="linear")
  opacity = np.zeros((8, 8), np.uint8)
  opacity[:, :4] = 255
  opacity_texture = builder.add_texture(opacity, colorspace="linear")
  materials = []
  for index, ref in enumerate((first, second)):
    active = initial_role or index == 1
    material = rw.Material(specular_weight=0.0)
    if active or mapped_normal or cutout:
      material = material.with_texture(Slot.BASE_COLOR, ref)
    if mapped_normal and active:
      material = material.with_texture(
        Slot.GEOMETRY_NORMAL, rw.scene.TextureRef(normal_texture, uv_set=ref.uv_set, uv_xform=ref.uv_xform)
      )
    if cutout and active:
      material = dataclasses.replace(
        material, ext=rw.scene.RaywarpExt(alpha_mode=AlphaMode.MASK, alpha_cutoff=0.5)
      ).with_texture(Slot.GEOMETRY_OPACITY, rw.scene.TextureRef(opacity_texture, uv_set=ref.uv_set, uv_xform=ref.uv_xform))
    materials.append(builder.add_material(material))
  mesh = builder.add_mesh(
    [[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 1.0, 0.0]],
    [[0, 1, 2], [0, 2, 3]],
    uvs=[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]],
    uvs1=np.array([[1.0, 0.0], [0.0, 0.0], [0.0, 1.0], [1.0, 1.0]]) if second_uv else None,
  )
  builder.add_instance("mesh", mesh=mesh, material=materials[selected])
  builder.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=10.0))
  return builder.build()


def _renderer(
  scene: rw.Scene,
  *,
  worlds: int = 1,
  vary: tuple[str, ...] = (),
  device: str = "cpu",
  backend: Literal["software", "optix"] = "software",
  fovy: float = 40.0,
) -> rw.Renderer[None]:
  """2 m above the quad, lit by the scene's lights only."""
  settings = {
    "shadows.enabled": False,
    "lighting.camera_light": False,
    "reflections.enabled": False,
    "outputs": rw.Outputs.of("hdr", "uv", "normal"),
    "performance.traversal": backend,
  }
  per_world = rw.PerWorld(material=list(vary))
  return host_renderer(
    scene, (0.0, 0.0, 2.0), fovy=fovy, res=16, nworld=worlds, device=device, per_world=per_world, settings=settings
  )


def _assert_swap_matches(first: rw.Scene, second: rw.Scene, least: float, fovy: float = 40.0) -> None:
  """World 1 of `first` swapped to its second material renders as `second`, made with it; world 0
  keeps its image. The two materials differ by more than `least`."""
  dynamic = _renderer(first, worlds=2, vary=("instance.material",), fovy=fovy)
  fresh = _renderer(second, fovy=fovy)
  dynamic.render(seed=17)
  before = required(dynamic.outputs.hdr).numpy().copy()
  dynamic.per_world["instance.material"].assign(np.array([[0], [1]], np.int32))
  dynamic.reset_worlds(wp.array([False, True], dtype=bool, device="cpu"))
  dynamic.render(seed=17)
  fresh.render(seed=17)
  actual, expected = required(dynamic.outputs.hdr).numpy(), required(fresh.outputs.hdr).numpy()
  np.testing.assert_array_equal(actual[0], before[0])
  assert float(np.max(np.abs(expected[0] - before[0]))) > least
  np.testing.assert_allclose(actual[1], expected[0], rtol=1e-5, atol=1e-6)
  for kind in ("normal", "uv"):
    a, b = (required(getattr(r.outputs, kind)).numpy() for r in (dynamic, fresh))
    np.testing.assert_allclose(a[1], b[0], atol=1e-6, err_msg=kind)


def _assert_replay_matches(first: rw.Scene, second: rw.Scene, backend: Literal["software", "optix"], fovy: float) -> None:
  """The same swap in a captured CUDA graph, and back, without a new capture."""
  traversal_device(backend)  # skips without OptiX
  dynamic = _renderer(first, worlds=2, vary=("instance.material",), device="cuda:0", backend=backend, fovy=fovy)
  fresh = _renderer(second, device="cuda:0", backend=backend, fovy=fovy)
  dynamic.render(seed=17)
  before = required(dynamic.outputs.hdr).numpy().copy()
  table = whole_table(dynamic.per_world["instance.material"])
  graph = dynamic.capture(seed=17)
  table.assign(np.array([[0], [1]], np.int32))
  graph.launch()
  actual = required(dynamic.outputs.hdr).numpy().copy()
  fresh.render(seed=17)
  np.testing.assert_array_equal(actual[0], before[0])
  np.testing.assert_allclose(actual[1], required(fresh.outputs.hdr).numpy()[0], rtol=1e-5, atol=1e-6)
  dynamic.render(seed=17)
  np.testing.assert_array_equal(required(dynamic.outputs.hdr).numpy(), actual)
  table.zero_()
  graph.launch()
  np.testing.assert_array_equal(required(dynamic.outputs.hdr).numpy(), before)


@pytest.mark.parametrize(
  ("kind", "effect", "initial_role"),
  [
    *((kind, effect, True) for kind in ("set", "transform") for effect in ("color", "normal", "cutout")),
    ("set", "color", False),
    ("transform", "normal", False),
    ("transform", "cutout", False),
    ("world", "color", False),
  ],
)
def test_a_swapped_material_samples_its_own_texture_coordinates(kind: UvKind, effect: str, initial_role: bool):
  """Another UV set, UV transform or world projection; `initial_role`: the first material has the
  map too."""
  first, second = (
    _scene(kind, selected=k, mapped_normal=effect == "normal", cutout=effect == "cutout", initial_role=initial_role)
    for k in (0, 1)
  )
  _assert_swap_matches(first, second, 0.1)


@pytest.mark.parametrize("backend", ["software", "optix"])
@pytest.mark.parametrize("kind", ["set", "transform"])
@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graph material mapping")
def test_live_material_uv_graph_uses_current_material(backend: Literal["software", "optix"], kind: UvKind):
  first, second = (_scene(kind, selected=k, mapped_normal=True, cutout=True) for k in (0, 1))
  _assert_replay_matches(first, second, backend, 40.0)


@pytest.mark.parametrize("backend", ["software", "optix"])
@pytest.mark.parametrize("shared", [False, True])
@pytest.mark.parametrize("shape", ["mesh", "box"])
def test_world_projected_cutout_follows_world_mask(backend: Literal["software", "optix"], shared: bool, shape: str):
  """A turned shape without UVs is cut away where world x > 0 (a world-projected opacity map)."""
  builder = rw.SceneBuilder()
  opacity = np.zeros((8, 8), np.uint8)
  opacity[:, :4] = 255
  texture = builder.add_texture(opacity, colorspace="linear")
  mat = builder.add_material(
    rw.Material(ext=rw.scene.RaywarpExt(alpha_mode=AlphaMode.MASK, alpha_cutoff=0.5)).with_texture(
      Slot.GEOMETRY_OPACITY,
      rw.scene.TextureRef(texture, uv_set=UV_SET_WORLD, uv_xform=((0.5, 0.0, 0.5), (0.0, 0.5, 0.5))),
    )
  )
  transform = np.array([[0, -1, 0, 0.15], [1, 0, 0, 0], [0, 0, 1, 0]], np.float64)
  if shape == "mesh":
    mesh = builder.add_mesh([[-1, -1, 0], [1, -1, 0], [1, 1, 0], [-1, 1, 0]], [[0, 1, 2], [0, 2, 3]])
    builder.add_instance("mesh", mesh=mesh, material=mat, xform=transform)
  else:
    transform[2, 3] = -0.05
    builder.add_instance("box", size=(1, 1, 0.05), material=mat, xform=transform)
  renderer = host_renderer(
    builder.build(),
    (0, 0, 2),
    fovy=40,
    res=16,
    nworld=2,
    device=traversal_device(backend),
    per_world=rw.PerWorld(pose=[] if shared else [0]),
    settings={"outputs": rw.Outputs.of("depth"), "performance.traversal": backend},
  )
  renderer.render()
  depth = required(renderer.outputs.depth).numpy()
  np.testing.assert_allclose(depth[:, 0, 4:12, 2:7], 2.0, atol=1e-5)  # world x < 0
  assert np.all(depth[:, 0, 4:12, 9:14] == 0.0)


def test_missing_second_uv_reports_and_uses_first_set():
  dynamic = _renderer(_scene("set", selected=0, second_uv=False), worlds=2, vary=("instance.material",))
  fresh = _renderer(_scene("set", selected=1, second_uv=False))
  dynamic.per_world["instance.material"].assign(np.array([[0], [1]], np.int32))
  dynamic.render(seed=17)
  fresh.render(seed=17)
  np.testing.assert_allclose(required(dynamic.outputs.hdr).numpy()[1], required(fresh.outputs.hdr).numpy()[0], atol=1e-6)
  assert dynamic.scene.report.dropped["gpu.material.swap_uv_set1_missing(set 0 used)"] == 1


type Effect = Literal["vertex_color", "vertex_alpha", "coat", "transmission"]


def _swap_scene(effect: Effect, *, selected: int, coat: float | None = None) -> rw.Scene:
  """A quad with vertex colors and two materials: a plain one and one with `effect`."""
  builder = rw.SceneBuilder()
  plain = rw.Material(base_color=(0.6, 0.6, 0.6), specular_weight=0.2, specular_roughness=0.6)
  if effect in ("vertex_color", "vertex_alpha"):
    changed = dataclasses.replace(plain, ext=rw.scene.RaywarpExt(flags=rw.scene.MaterialFlags.VERTEX_COLOR))
  elif effect == "coat":
    changed = dataclasses.replace(plain, coat_weight=1.0, coat_roughness=0.2)
  else:
    changed = dataclasses.replace(plain, transmission_weight=0.8)
  if coat is not None:
    changed = dataclasses.replace(changed, coat_weight=coat)
  materials = [builder.add_material(material) for material in (plain, changed)]
  mesh = builder.add_mesh(
    [[-3, -3, 0], [3, -3, 0], [3, 3, 0], [-3, 3, 0]],
    [[0, 1, 2], [0, 2, 3]],
    colors=[[0.05, 1.0, 0.1, 0.25 if effect == "vertex_alpha" else 1.0]] * 4,
  )
  builder.add_instance("mesh", mesh=mesh, material=materials[selected])
  builder.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=1000.0))
  return builder.build()


def test_a_world_that_takes_a_see_through_material_raises():
  """Every world has the same glass: a swap to a clear material in one world is refused."""
  renderer = _renderer(_swap_scene("transmission", selected=0), worlds=2, vary=("instance.material",))
  renderer.render(seed=17)
  renderer.per_world["instance.material"].assign(np.array([[0], [1]], np.int32))
  renderer.render(seed=17)
  with pytest.raises(ValueError, match="see-through material it was not made with"):
    renderer.close()


@pytest.mark.parametrize("effect", ["vertex_color", "vertex_alpha", "coat"])
def test_a_swapped_material_brings_its_shading(effect: Effect):
  """A feature that only the unused material has (vertex color, coat) is ready for the swap."""
  first, second = (_swap_scene(effect, selected=k) for k in (0, 1))
  _assert_swap_matches(first, second, 1e-3, fovy=100.0)


def test_a_swapped_material_takes_its_worlds_coat():
  """A swap and a per-world coat weight together equal a scene made with both."""
  vary = ("instance.material", "coat_weight")
  dynamic = _renderer(_swap_scene("vertex_color", selected=0), worlds=2, vary=vary)
  fresh = _renderer(_swap_scene("vertex_color", selected=1, coat=0.4))
  dynamic.per_world["instance.material"].assign(np.array([[0], [1]], np.int32))
  dynamic.per_world["material.coat_weight"].assign(np.array([[0, 0], [0, 0.4]], np.float32))
  dynamic.render(seed=17)
  fresh.render(seed=17)
  actual, expected = required(dynamic.outputs.hdr).numpy()[1], required(fresh.outputs.hdr).numpy()[0]
  np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-6)
  # A re-bound material table is read, no-material included.
  dynamic.bind_per_world("instance.material", wp.array([[0], [-1]], dtype=int, device="cpu"))
  dynamic.render(seed=17)
  assert dynamic.debug.frame().instance_shading.numpy()[1, 0] == 0


def test_explicit_shading_override_wins_over_selected_material():
  vary = ("instance.material", "instance.shading")
  renderer = _renderer(_swap_scene("vertex_color", selected=0), worlds=2, vary=vary)
  renderer.render(seed=17)
  before = required(renderer.outputs.hdr).numpy().copy()
  renderer.per_world["instance.material"].assign(np.array([[0], [1]], np.int32))
  whole_table(renderer.per_world["instance.shading"]).zero_()
  renderer.render(seed=17)
  np.testing.assert_array_equal(required(renderer.outputs.hdr).numpy(), before)


@pytest.mark.parametrize("backend", ["software", "optix"])
@pytest.mark.parametrize("effect", ["vertex_color", "coat"])
@pytest.mark.skipif(not wp.is_cuda_available(), reason="CUDA graph material shading")
def test_material_shading_selection_replays_without_reprepare(effect: Effect, backend: Literal["software", "optix"]):
  first, second = (_swap_scene(effect, selected=k) for k in (0, 1))
  _assert_replay_matches(first, second, backend, 100.0)
