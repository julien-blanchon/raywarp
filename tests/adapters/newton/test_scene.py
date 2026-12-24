"""rw.integrations.newton.scene: Newton model -> host Scene, uploaded bound to the bodies (Warp CPU
device)."""

import sys
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import warp as wp
from conftest import required

newton = pytest.importorskip("newton")

import raywarp as rw
import raywarp.integrations.newton as rw_newton
from raywarp._base.types import ShapeType
from raywarp.core.pipeline.worlds.sharing import Layout
from raywarp.core.post.grading.color import srgb_to_linear
from raywarp.integrations.newton import build
from raywarp.integrations.newton.binding import NewtonBinding
from raywarp.integrations.newton.types import NewtonState
from raywarp.settings.fields import DEFAULT_EV100, OutputKind, exposure_from_ev100


def _gpu(model: newton.Model, lighting: rw.Lighting | None = None) -> rw.GpuScene[NewtonState]:
  """The uploaded scene of `rw.integrations.newton.load(model, lighting=lighting)`, bound to the
  model's bodies."""
  host = rw_newton.load(model, lighting=lighting)
  return rw.upload(host, model.device, binding=rw_newton.binding(host, model))


def _tetra() -> newton.Mesh:
  """A unit tetrahedron."""
  verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
  faces = np.array([0, 2, 1, 0, 1, 3, 1, 2, 3, 2, 0, 3], dtype=np.int32)
  return newton.Mesh(verts, faces)


def test_lighting_takes_lights_only():
  with pytest.raises(TypeError, match=r"rw\.Light"):
    rw.Lighting(["area"])  # pyrefly: ignore[bad-argument-type]  # not a Light on purpose


_IDENTITY = wp.quat_identity()


def _body(pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> tuple[newton.ModelBuilder, int]:
  """A builder with one body at `pos`, and the body."""
  builder = newton.ModelBuilder()
  return builder, builder.add_body(xform=wp.transform(pos, _IDENTITY))


def _box_world(color: tuple[float, float, float] | None = None, half: float = 0.5, z: float = 0.0) -> newton.ModelBuilder:
  """A world of one cube body at height `z`."""
  builder, body = _body((0.0, 0.0, z))
  builder.add_shape_box(body, hx=half, hy=half, hz=half, color=color)
  return builder


def _finalize(worlds: list[newton.ModelBuilder], scene: newton.ModelBuilder | None = None) -> newton.Model:
  """The CPU model of `scene`'s global shapes (none) and one world per builder."""
  scene = scene or newton.ModelBuilder()
  for world in worlds:
    scene.add_world(world)
  return scene.finalize(device="cpu")


def _object_worlds(objects: list[str], *, ground: bool = True) -> newton.Model:
  """One world per object kind (on a body at the origin, colored by kind), plus a global ground."""

  def world(kind: str) -> newton.ModelBuilder:
    builder, body = _body()
    if kind == "sphere":
      builder.add_shape_sphere(body, radius=0.5, color=(0.9, 0.1, 0.1))
    elif kind == "box":
      builder.add_shape_box(body, hx=0.5, hy=0.5, hz=0.2, color=(0.1, 0.9, 0.1))
    else:
      builder.add_shape_capsule(body, radius=0.2, half_height=0.3, color=(0.1, 0.1, 0.9))
    return builder

  scene = newton.ModelBuilder()
  if ground:
    scene.add_shape_box(-1, xform=wp.transform((0.0, 0.0, -1.0), _IDENTITY), hx=5.0, hy=5.0, hz=0.1)
  return _finalize([world(kind) for kind in objects], scene)


_TOP = {"sphere": 3.5, "box": 3.8, "capsule": 3.5}  # depths from 4 m above (the capsule along +Z)


def _above(
  gpu: rw.GpuScene[NewtonState], nworld: int, *outputs: OutputKind, per_world: rw.PerWorld | None = None
) -> rw.Renderer[NewtonState]:
  """A 9 x 9 renderer of `outputs` 4 m above the origin of each world, looking down -Z."""
  settings = rw.RenderSettings(outputs=rw.Outputs.of(*outputs), gi=rw.settings.GI(enabled=False))
  r = rw.Renderer(
    gpu, nworld=nworld, cameras=[rw.CameraSpec(fovy=30.0)], resolution=(9, 9), settings=settings, per_world=per_world
  )
  r.camera_pose.assign(np.array([[(0.0, 0.0, 4.0, 0.0, 0.0, 0.0, 1.0)]] * nworld, np.float32))
  return r


def _centre(image: wp.array | None) -> np.ndarray:
  """(nworld, ...) the centre pixel of each world's one camera."""
  return required(image).numpy()[:, 0, 4, 4]


def _poses_only(gpu: rw.GpuScene[NewtonState], nworld: int) -> rw.Renderer[NewtonState]:
  """A small depth renderer, for tests that read the instance poses."""
  settings = rw.RenderSettings(outputs=rw.Outputs.of("depth"))
  return rw.Renderer(gpu, nworld=nworld, cameras=[rw.CameraSpec()], resolution=(8, 8), settings=settings)


def test_worlds_of_different_objects_pool_them_and_show_their_own():
  """Equal shapes share an instance, each world shows its own object and color, and remapping
  the worlds (`StateView.world_indices`) shows the other objects with no recompile."""
  kinds = ["sphere", "box", "capsule", "sphere"]
  model = _object_worlds(kinds)
  gpu = _gpu(model)
  assert gpu.ninstance == 4  # sphere, box, capsule (world 3's sphere is world 0's column) + ground
  r = _above(gpu, 4, "depth", "albedo")
  state = model.state()
  red, green, blue = srgb_to_linear(np.array([[0.9, 0.1, 0.1], [0.1, 0.9, 0.1], [0.1, 0.1, 0.9]]))
  albedo = {"sphere": red, "box": green, "capsule": blue}

  def check(sim: NewtonState, shown: list[str]) -> None:
    out = r.render(sim)
    np.testing.assert_allclose(_centre(out.depth), [_TOP[k] for k in shown], atol=1e-3)
    np.testing.assert_allclose(_centre(out.albedo), [albedo[k] for k in shown], atol=1e-4)

  check(state, kinds)
  features, executables = r.features, _loaded_executables()
  order = [2, 1, 0, 1]
  view = rw_newton.StateView(state, world_indices=wp.array(order, dtype=wp.int32, device="cpu"))
  check(view, [kinds[w] for w in order])
  assert r.features is features and _loaded_executables() == executables


def test_per_world_colors_keep_the_pooled_objects_hidden():
  """`PerWorld(material=["color"])` over pooled objects tints each world's object by its table row
  and keeps the other worlds' objects hidden."""
  kinds = ["sphere", "box", "capsule", "sphere"]
  model = _object_worlds(kinds)
  r = _above(_gpu(model), 4, "depth", "albedo", per_world=rw.PerWorld(material=["color"]))
  table, state = r.per_world["instance.color"], model.state()
  tint = np.array([[0.2, 0.4, 0.6], [0.6, 0.2, 0.4], [0.4, 0.6, 0.2], [0.5, 0.5, 0.5]], np.float32)
  albedo = []
  for rgb in (np.ones_like(tint), tint):
    colors = table.numpy()
    colors[:, :, :3] = rgb[:, None]
    colors[:, :, 3] = 1.0  # every object opaque in the table: the binding still hides the others
    table.assign(colors)
    out = r.render(state)
    np.testing.assert_allclose(_centre(out.depth), [_TOP[k] for k in kinds], atol=1e-3)
    albedo.append(_centre(out.albedo)[:, :3].copy())
  np.testing.assert_allclose(albedo[1], tint * albedo[0], rtol=1e-4, atol=1e-6)
  r.close()


def test_shape_rows_pool_the_worlds_shapes():
  """A world's j-th shape of a kind is in that kind's j-th column (-1: none), world 0's order
  first, the global shapes last; `source_rows` finds the same columns from the scene's shapes."""
  model = _object_worlds(["sphere", "box", "box", "capsule"], ground=False)
  rows = build.shape_rows(model, None, merge_worlds=False)
  np.testing.assert_array_equal(rows, [[0, -1, -1], [-1, 1, -1], [-1, 2, -1], [-1, -1, 3]])
  np.testing.assert_array_equal(build.representatives(rows), [0, 1, 3])
  np.testing.assert_array_equal(build.source_rows(model, build.representatives(rows), merge_worlds=False), rows)
  # A stale scene without an instance for a world's shape raises instead of hiding it.
  with pytest.raises(ValueError, match="has no instance of shape 1"):
    build.source_rows(model, np.array([0], np.int32), merge_worlds=False)

  other = newton.Mesh(np.array([[0, 0, 0], [2, 0, 0], [0, 2, 0], [0, 0, 2]], np.float32), _tetra().indices)
  worlds = []
  for mesh in (_tetra(), _tetra(), other):
    builder, body = _body()
    builder.add_shape_sphere(body, radius=0.2)
    builder.add_shape_mesh(body, mesh=mesh)
    worlds.append(builder)
  scene = newton.ModelBuilder()
  scene.add_shape_box(-1, hx=1.0, hy=1.0, hz=0.1)
  model = _finalize(worlds, scene)
  # Global box 0; meshes equal by value share a column, the other mesh has its own.
  np.testing.assert_array_equal(
    build.shape_rows(model, None, merge_worlds=False), [[1, 2, -1, 0], [3, 4, -1, 0], [5, -1, 6, 0]]
  )
  for shapes in ([-1], [model.shape_count]):
    with pytest.raises(ValueError, match="out-of-range shape index"):
      build.shape_rows(model, shapes, merge_worlds=True)


def test_worlds_differing_only_in_unrendered_shapes_build_and_bind():
  """An extra site and invisible shape in world 1 do not count: one instance, posed in world 1 from
  world 1's body."""
  worlds = []
  for extra in (False, True):
    builder, body = _body((0.0, 0.0, 0.5))
    if extra:
      builder.add_site(body, label="tip")
      builder.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(is_visible=False))
    builder.add_shape_sphere(body, radius=0.2)
    worlds.append(builder)
  model = _finalize(worlds)
  gpu = _gpu(model)
  assert gpu.ninstance == 1
  r = _poses_only(gpu, 2)
  state = model.state()
  q = state.body_q.numpy()
  q[1, :3] = (0.0, 0.0, 3.0)  # world 1's body
  state.body_q.assign(q)
  r.render(state)
  np.testing.assert_allclose(required(r.poses).pos.numpy()[:, 0], [[0.0, 0.0, 0.5], [0.0, 0.0, 3.0]], atol=1e-6)


def test_scales_rounded_differently_pool_into_one_column():
  """Worlds whose sphere radii differ by 1 float32 ulp hold the same shape: one column."""
  worlds = []
  first = np.array([0.2], np.float32)
  for radius in (*first.tolist(), *np.nextafter(first, first + 1.0).tolist()):
    builder, body = _body()
    builder.add_shape_sphere(body, radius=radius)
    worlds.append(builder)
  rows = build.shape_rows(_finalize(worlds), None, merge_worlds=False)
  assert rows.shape == (2, 1) and (rows >= 0).all()


def test_shared_meshes_share_one_core_mesh():
  mesh = _tetra()
  builder = newton.ModelBuilder()
  for x in (0.0, 1.5):
    builder.add_shape_mesh(-1, mesh=mesh, xform=wp.transform((x, 0.0, 0.0), wp.quat_identity()))
  builder.add_shape_mesh(-1, mesh=mesh, scale=(2.0, 2.0, 2.0))
  scene = _gpu(builder.finalize(device="cpu"))
  assert scene.ninstance == 3
  assert scene.meshes.nmesh == 2  # one core mesh for both unscaled shapes, the scaled one's copy
  np.testing.assert_allclose(scene.meshes.points[1], 2.0 * scene.meshes.points[0], rtol=1e-6)


def _box_replicas(x: float = 0.0) -> newton.Model:
  """Two worlds of a box offset by `x` on a body at 1 m, on a ground plane."""
  item, body = _body((0.0, 0.0, 1.0))
  item.add_shape_box(body, xform=wp.transform((x, 0.0, 0.0), _IDENTITY), hx=0.1, hy=0.1, hz=0.1)
  builder = newton.ModelBuilder()
  builder.replicate(item, 2, spacing=(0.0, 0.0, 0.0))
  builder.add_ground_plane()
  return builder.finalize(device="cpu")


def test_binding_poses_follow_bodies_per_world_and_state_swaps():
  """render(state) writes body_q * local into the instance poses of each world, every call."""
  model = _box_replicas(0.1)
  scene = _gpu(model)
  assert scene.ninstance == 2  # the box of world 0 (bound per world) and the shared ground
  r = _poses_only(scene, 2)
  state_0, state_1 = model.state(), model.state()
  q = state_1.body_q.numpy()
  q[1, :3] = (1.0, 2.0, 3.0)  # world 1's box
  state_1.body_q.assign(q)
  pos = required(r.poses).pos
  r.render(state_0)
  np.testing.assert_allclose(pos.numpy()[:, 0], [[0.1, 0.0, 1.0], [0.1, 0.0, 1.0]], atol=1e-6)
  r.render(state_1)  # a swapped state is resolved on the call
  np.testing.assert_allclose(pos.numpy()[:, 0], [[0.1, 0.0, 1.0], [1.1, 2.0, 3.0]], atol=1e-6)
  r.render(rw_newton.StateView(state_1, world_indices=wp.array([1, 1], dtype=wp.int32)))
  np.testing.assert_allclose(pos.numpy()[:, 0], [[1.1, 2.0, 3.0], [1.1, 2.0, 3.0]], atol=1e-6)
  assert r.layout.nshared == 0  # planes stay per world
  assert np.allclose(pos.numpy()[:, 1], 0.0)  # the ground stays put


def test_pose_buffers_of_two_renderers_keep_their_own_columns():
  """Two pose layouts of one scene: each buffer is written with its own columns, whichever was
  allocated last."""
  model = _box_replicas()
  binding = _gpu(model).binding
  assert isinstance(binding, NewtonBinding)
  device = wp.get_device("cpu")
  box_only = binding.allocate(2, np.array([0]), device=device)
  ground_and_box = binding.allocate(2, np.array([1, 0]), device=device)
  state = model.state()
  q = state.body_q.numpy()
  q[:, :3] = moved = [(1.0, 0.0, 1.0), (2.0, 0.0, 1.0)]
  state.body_q.assign(q)
  binding.write(box_only, state)
  np.testing.assert_allclose(box_only.pos.numpy()[:, 0], moved, atol=1e-6)
  binding.write(ground_and_box, state)
  np.testing.assert_allclose(ground_and_box.pos.numpy()[:, 1], moved, atol=1e-6)
  np.testing.assert_allclose(ground_and_box.pos.numpy()[:, 0], 0.0, atol=1e-6)


def _scenery_model(nworld: int) -> tuple[newton.Model, newton.State]:
  """Per world: a body box and two static props; global scenery: box, mesh, cylinder, sphere."""
  item = newton.ModelBuilder()
  body = item.add_body(xform=wp.transform((0.0, 0.0, 0.5), wp.quat_identity()))
  item.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1)
  item.add_shape_sphere(-1, xform=wp.transform((0.4, 0.3, 0.15), wp.quat_identity()), radius=0.15)
  item.add_shape_capsule(-1, xform=wp.transform((-0.4, 0.3, 0.2), wp.quat_identity()), radius=0.05, half_height=0.2)
  builder = newton.ModelBuilder()
  builder.add_shape_box(-1, xform=wp.transform((0.0, 1.0, 0.5), wp.quat_identity()), hx=1.0, hy=0.05, hz=0.5)
  tetra = wp.transform((-0.5, -0.4, 0.0), wp.quat_identity())
  builder.add_shape_mesh(-1, mesh=_tetra(), xform=tetra, scale=(0.3, 0.3, 0.3))
  builder.add_shape_cylinder(-1, xform=wp.transform((0.6, -0.5, 0.3), wp.quat_identity()), radius=0.1, half_height=0.3)
  builder.add_shape_sphere(-1, xform=wp.transform((-0.7, 0.6, 0.2), wp.quat_identity()), radius=0.12)
  builder.replicate(item, nworld, spacing=(0.0, 0.0, 0.0))
  builder.add_ground_plane()
  model = builder.finalize(device="cpu")
  state = model.state()
  q = state.body_q.numpy()
  q[:, :3] = [(0.05 * w, 0.0, 0.5 + 0.1 * w) for w in range(nworld)]
  state.body_q.assign(q)
  return model, state


def _lights() -> rw.Lighting:
  """A directional and a point light."""
  lights = [rw.Light.sun((-0.4, 0.5, -0.75)), rw.Light.point((0.5, -0.5, 1.5))]
  return rw.Lighting(lights)


def _scenery_renderer(
  scene: rw.GpuScene[NewtonState],
  nworld: int,
  settings: rw.RenderSettings | None = None,
  per_world: rw.PerWorld | None = None,
) -> rw.Renderer[NewtonState]:
  """The renderer (default: depth, software traversal) of one camera per world over the scenery."""
  if settings is None:
    settings = rw.RenderSettings(outputs=rw.Outputs.of("depth"), performance=rw.settings.Performance(traversal="software"))
  r = rw.Renderer(
    scene, nworld=nworld, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(24, 16), settings=settings, per_world=per_world
  )
  rot = wp.quat_from_matrix(wp.mat33(1.0, 0.0, 0.0, 0.0, 0.5, -0.866, 0.0, 0.866, 0.5))
  r.camera_pose.assign(np.tile(np.array([0.0, -2.5, 1.5, *rot], np.float32), (nworld, 1, 1)))
  return r


def _render(  # noqa: PLR0913  # the scene and keyword options
  scene: rw.GpuScene[NewtonState],
  state: NewtonState,
  nworld: int,
  prepare: Callable[[rw.Renderer[NewtonState]], None] | None = None,
  *,
  per_world: rw.PerWorld | None = None,
  layout: Callable[[Layout], None] | None = None,
) -> np.ndarray:
  """(nworld, pixels) rgba and depth of one camera per world."""
  settings = rw.RenderSettings(
    outputs=rw.Outputs.of("rgb", "depth"),
    performance=rw.settings.Performance(traversal="software"),
    shadows=rw.settings.Shadows(enabled=True),
    # No light grid: instances declared per world do not occlude its rays (they may move), so
    # culling differs between shared scenery and per-world copies by design.
    lighting=rw.settings.Lights(light_grid=False),
    exposure=rw.settings.Exposure(mode="manual", ev100=DEFAULT_EV100),  # worlds are compared pixel for pixel
    gi=rw.settings.GI(enabled=False),  # per-world copies vs shared scenery: the direct terms
  )
  r = _scenery_renderer(scene, nworld, settings, per_world)
  if layout is not None:
    layout(r.layout)
  if prepare is not None:
    prepare(r)
  r.render(state)
  rgba = required(r.outputs.rgb).numpy().reshape(nworld, -1).astype(np.float64)
  return np.concatenate([rgba, required(r.outputs.depth).numpy().reshape(nworld, -1)], axis=1)


def test_shared_scenery_renders_as_per_world_copies():
  """Global static shapes are stored once (layout.nshared) and render as per-world copies."""
  nworld = 3
  model, state = _scenery_model(nworld)
  scene = _gpu(model, lighting=_lights())

  def shared_layout(layout: Layout) -> None:
    # The 4 global shapes and each world's 2 static props (placed alike in every world: Newton's
    # replicas of one shape); the box and the ground plane per world.
    assert (layout.nshared, layout.ncolumn) == (6, 2)

  def copied_layout(layout: Layout) -> None:
    assert layout.nshared == 0

  copies = rw.PerWorld(pose=["*"])
  np.testing.assert_array_equal(
    _render(scene, state, nworld, layout=shared_layout), _render(scene, state, nworld, per_world=copies, layout=copied_layout)
  )

  def randomise(r: rw.Renderer[NewtonState]) -> None:  # per-world appearance of the (shared) scenery and lights
    base = r.per_world["material.base_color"]
    b = base.numpy()
    b[1, :, :3] *= 0.4
    base.assign(b)
    li = r.per_world["light.strength"]
    v = li.numpy()
    v[2] *= 0.5
    li.assign(v)

  looks = {"material": ["base_color"], "light": ["strength"]}
  shared, copied = rw.PerWorld(**looks), rw.PerWorld(pose=["*"], **looks)
  np.testing.assert_array_equal(
    _render(scene, state, nworld, randomise, per_world=shared), _render(scene, state, nworld, randomise, per_world=copied)
  )


def test_moved_global_shape_raises():
  """Shared scenery is static: a shape moved in model.shape_transform raises a frame later."""
  nworld = 2
  model, state = _scenery_model(nworld)
  scene = _gpu(model, lighting=_lights())
  cylinder = int(np.flatnonzero(model.shape_type.numpy() == int(newton.GeoType.CYLINDER))[0])
  r = _scenery_renderer(scene, nworld)
  r.render(state)
  tf = model.shape_transform.numpy()
  tf[cylinder, 0] -= 0.5
  model.shape_transform.assign(tf)
  r.render(state)
  with pytest.raises(ValueError, match=r"shared scenery .* moved or changed after the first frame"):
    r.render(state)


def test_domain_randomisation_on_shared_scenery():
  """Per-world lights (intensity, color, position) and prop poses leave world 0 unchanged."""
  nworld = 4
  model, state = _scenery_model(nworld)
  cylinder = int(np.flatnonzero(model.shape_type.numpy() == int(newton.GeoType.CYLINDER))[0])
  scene = _gpu(model, lighting=_lights())
  binding = scene.binding
  assert isinstance(binding, NewtonBinding)
  inst = int(np.flatnonzero(binding.shape0 == cylinder)[0])
  name = inst  # an instance index (Newton labels may repeat)
  per_world = rw.PerWorld(pose=[name], light=["strength", "color", "pos"])
  base = _render(scene, state, nworld, per_world=per_world)

  def randomise(r: rw.Renderer[NewtonState]) -> None:
    intensity = r.per_world["light.strength"]  # (nworld, nlight): only this field gets per-world rows
    i = intensity.numpy()
    i[1] *= 0.5
    intensity.assign(i)
    color = r.per_world["light.color"]
    c = color.numpy()
    c[2] = (1.0, 0.3, 0.3)
    color.assign(c)
    pos = r.per_world["light.pos"]
    p = pos.numpy()
    p[3, 1] += np.array([0.0, 1.0, 0.0])
    pos.assign(p)
    assert intensity.shape == (nworld, 2) and pos.shape == (nworld, 2)
    # The cylinder was declared per world (the other global shapes and the worlds' static props
    # are shared): move it in world 3.
    assert r.layout.nshared == 5
    cyl = r.per_world.columns("instance.pos", name)
    c = cyl.numpy()
    c[3, 0, 0] += 0.2
    cyl.assign(c)

  out = _render(scene, state, nworld, randomise, per_world=per_world)
  np.testing.assert_array_equal(out[0], base[0])
  assert all(np.any(out[w] != base[w]) for w in range(1, nworld))


def test_host_scene_instances_are_shared_unless_posed_per_world():
  """A host scene's instances are shared unless the Renderer's PerWorld poses them per world."""
  builder = rw.SceneBuilder()
  mat = builder.add_material(rw.Material(base_color=(0.8, 0.8, 0.8)))
  floor = np.eye(4)[:3]
  floor[2, 3] = -0.3
  builder.add_instance("box", material=mat, size=(2.0, 2.0, 0.1), xform=floor)
  builder.add_instance("box", material=mat, size=(0.2, 0.2, 0.2), xform=np.eye(4)[:3])
  builder.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=3.0, angle=0.0, xform=np.eye(4)[:3]))
  host = builder.build()
  scene = rw.upload(host, device="cpu")
  settings = rw.RenderSettings(outputs=rw.Outputs.of("depth"), performance=rw.settings.Performance(traversal="software"))
  cams = [rw.CameraSpec(fovy=40.0)]
  assert rw.Renderer(scene, nworld=2, cameras=cams, resolution=(8, 8), settings=settings).layout.nshared == 2
  r = rw.Renderer(scene, nworld=2, cameras=cams, resolution=(8, 8), settings=settings, per_world=rw.PerWorld(pose=[1]))
  assert (r.layout.nshared, r.layout.ncolumn) == (1, 1)
  pose = np.zeros((2, 1, 7), np.float32)
  pose[..., 2] = 3.0
  pose[..., 6] = 1.0
  r.camera_pose.assign(pose)
  pos = r.per_world.columns("instance.pos", 1)
  assert pos.shape == (2, 1)
  p = pos.numpy()
  p[1, 0] = (5.0, 0.0, 0.0)  # world 1's box moves out of view
  pos.assign(p)
  depth = required(r.render().depth).numpy().reshape(2, -1)
  assert depth[0].min() < depth[1].min()  # world 0 sees the box, world 1 the floor behind it


def test_png_envmap_is_srgb_decoded(tmp_path):
  """An 8-bit (PNG) environment map holds sRGB values: decoded to linear radiance."""
  from PIL import Image

  path = tmp_path / "sky.png"
  Image.fromarray(np.full((8, 16, 3), 128, np.uint8)).save(path)
  builder = newton.ModelBuilder()
  builder.add_shape_sphere(-1, xform=wp.transform((0.0, 0.0, -50.0), wp.quat_identity()), radius=0.1)
  model = builder.finalize(device="cpu")
  scene = _gpu(model, lighting=rw.Lighting(envmap=str(path), envmap_intensity=1.0))
  # Exposure 1 (ev100 = log2(1 / 1.2)): the HDR output is the environment's radiance.
  settings = rw.RenderSettings(outputs=rw.Outputs.of("hdr")).replace(
    **{"exposure.mode": "manual", "exposure.ev100": float(np.log2(1.0 / 1.2))}
  )
  r = rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=30.0)], resolution=(8, 8), settings=settings)
  hdr = required(r.render(model.state()).hdr).numpy()
  expected = ((128.0 / 255.0 + 0.055) / 1.055) ** 2.4  # 0.216, not 0.502
  np.testing.assert_allclose(hdr, expected, rtol=0.02)


def test_opacity_zero_shapes_are_not_rendered():
  """A shape of opacity 0 neither shows nor blocks rays."""
  builder = newton.ModelBuilder()
  builder.add_shape_sphere(-1, radius=0.2)
  builder.add_shape_box(-1, hx=0.5, hy=0.5, hz=0.5, opacity=0.0)
  scene = _gpu(builder.finalize(device="cpu"))
  assert scene.ninstance == 1
  assert scene.instance_type.numpy().tolist() == [int(ShapeType.SPHERE)]


def _usd_body(tmp_path: Path, nworld: int) -> tuple[newton.Model, str]:
  """A stage of a body's visual cube (0.3 m along x) and a static ground, and the model of
  `nworld` replicas of the body, labelled with its prim path as Newton's importer does."""
  pxr = pytest.importorskip("pxr")
  from pxr import UsdGeom, UsdPhysics

  path = str(tmp_path / "body.usda")
  stage = pxr.Usd.Stage.CreateNew(path)
  UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
  UsdGeom.SetStageMetersPerUnit(stage, 1.0)
  body = UsdGeom.Xform.Define(stage, "/World/Body")
  UsdGeom.XformCommonAPI(body).SetTranslate((0.0, 0.0, 1.0))
  UsdPhysics.RigidBodyAPI.Apply(body.GetPrim())
  cube = UsdGeom.Cube.Define(stage, "/World/Body/Visual")
  cube.CreateSizeAttr(0.2)
  UsdGeom.XformCommonAPI(cube).SetTranslate((0.3, 0.0, 0.0))
  ground = UsdGeom.Cube.Define(stage, "/World/Ground")
  UsdGeom.XformCommonAPI(ground).SetScale((5.0, 5.0, 0.1))
  stage.GetRootLayer().Save()
  item = newton.ModelBuilder()
  b = item.add_body(xform=wp.transform((0.0, 0.0, 1.0), _IDENTITY), label="/World/Body")
  at = wp.transform((0.3, 0.0, 0.0), _IDENTITY)
  item.add_shape_box(b, xform=at, hx=0.1, hy=0.1, hz=0.1, label="/World/Body/Visual")
  builder = newton.ModelBuilder()
  builder.replicate(item, nworld, spacing=(0.0, 0.0, 0.0))
  return builder.finalize(device="cpu"), path


def test_usd_visuals_bind_to_bodies_by_prim_path(tmp_path):
  model, stage = _usd_body(tmp_path, 1)
  host = rw_newton.load_usd(model, stage)
  r = _poses_only(rw.upload(host, model.device, binding=rw_newton.binding(host, model, stage=stage)), 1)
  state = model.state()
  q = state.body_q.numpy()
  q[0, :3] += (0.0, 2.0, 0.0)
  state.body_q.assign(q)
  r.render(state)
  # The body's cube is per world, the ground shared.
  np.testing.assert_allclose(required(r.poses).pos.numpy()[0, 0], [0.3, 2.0, 1.0], atol=1e-5)
  assert r.layout.nshared == 1 and r.layout.compact
  np.testing.assert_allclose(r.debug.frame().shared_pos.numpy()[0], [0.0, 0.0, 0.0], atol=1e-5)


def test_merged_usd_scene_draws_every_world(tmp_path):
  """With merge_worlds (one render world) the USD visuals of every Newton world are drawn."""
  model, path = _usd_body(tmp_path, 3)
  merged = rw_newton.Options(merge_worlds=True)
  host = rw_newton.load_usd(model, path, adapter=merged)
  with pytest.raises(ValueError, match="stage="):
    rw_newton.binding(host, model, adapter=merged)
  bound = rw_newton.binding(host, model, stage=path, adapter=merged)
  r = _poses_only(rw.upload(host, model.device, binding=bound), 1)
  state = model.state()
  q = state.body_q.numpy()
  q[:, 0] = [0.0, 1.0, 2.0]  # world w's body at x = w
  state.body_q.assign(q)
  r.render(state)
  pos = required(r.poses).pos.numpy()[0]
  np.testing.assert_allclose(sorted(pos[np.isclose(pos[:, 2], 1.0), 0]), [0.3, 1.3, 2.3], atol=1e-5)


def test_scene_is_a_host_scene_with_the_headlight_as_lights():
  """The headlight loads as a CAMERA light (diffuse) and an AMBIENT light (at the scene's
  exposure)."""
  builder = newton.ModelBuilder()
  builder.add_shape_box(-1, hx=0.5, hy=0.5, hz=0.5)
  model = builder.finalize(device="cpu")
  ev100 = 2.0
  headlight = rw.Headlight(ambient=(0.1, 0.2, 0.3), diffuse=(0.4, 0.5, 0.6))
  host = rw_newton.load(model, lighting=rw.Lighting(headlight=headlight, ev100=ev100))
  assert isinstance(host, rw.Scene)
  kinds = host.lights.kind.tolist()
  assert kinds == [int(rw.scene.LightKind.CAMERA), int(rw.scene.LightKind.AMBIENT)]
  gpu = rw.upload(host, model.device, binding=rw_newton.binding(host, model))
  assert gpu.nlight == 0  # display lights have no light slot
  assert gpu.headlight.active
  np.testing.assert_allclose(gpu.headlight.color, (0.4, 0.5, 0.6), rtol=1e-6)
  exposure = exposure_from_ev100(ev100)
  np.testing.assert_allclose(gpu.environment.ambient, np.array([0.1, 0.2, 0.3]) / exposure, rtol=1e-6)
  dark = rw.upload(rw_newton.load(model), model.device)
  assert not dark.headlight.active and dark.environment.ambient == (0.0, 0.0, 0.0)


def test_short_world_indices_raise_instead_of_reading_past_them():
  model, state = _scenery_model(2)
  settings = rw.RenderSettings(outputs=rw.Outputs.of("depth"))
  r = rw.Renderer(_gpu(model), nworld=2, cameras=[rw.CameraSpec()], resolution=(4, 4), settings=settings)
  with pytest.raises(ValueError, match="world_indices has 1 entries for 2 render worlds"):
    r.render(rw_newton.StateView(state, world_indices=wp.array([1], dtype=wp.int32)))


def test_merged_scene_bound_per_world_raises():
  model, _ = _scenery_model(2)
  host = rw_newton.load(model, adapter=rw_newton.Options(merge_worlds=True))
  with pytest.raises(ValueError, match="merge_worlds=True"):
    rw_newton.binding(host, model)


def test_front_end_options_are_render_settings_keys():
  """The front ends' keyword options are RenderSettings keys; lighting goes through `lighting=`."""
  from raywarp.integrations.newton.options import render_options

  with pytest.raises(TypeError, match="lighting="):
    render_options({"envmap": "sky.hdr"}, (), "test")
  with pytest.raises(TypeError, match="sets \\['outputs'\\] itself"):
    render_options({"outputs": None}, ("outputs",), "test")
  assert render_options({"exposure.ev100": 9.0, "aa": rw.settings.AntiAliasing()}, (), "test")["exposure.ev100"] == 9.0


def test_compose_many_is_bit_equal_to_warp():
  from raywarp.integrations.newton import xform32

  rng = np.random.default_rng(0)

  def poses(n: int) -> np.ndarray:
    q = rng.normal(size=(n, 4))
    return np.concatenate([rng.normal(size=(n, 3)) * 10.0, q / np.linalg.norm(q, axis=1, keepdims=True)], axis=1)

  a, b = poses(2000), poses(2000)
  many = xform32.compose_many(a, b)
  one = np.array([xform32.compose(x, y) for x, y in zip(a, b, strict=True)], np.float32)
  np.testing.assert_array_equal(many.view(np.uint32), one.view(np.uint32))


def test_a_scene_of_explicit_shapes_binds_with_the_same_shapes():
  """A scene built with explicit `shapes` (an invisible box too) binds with the same `shapes`;
  without them the binding says so."""
  world, body = _body((0.0, 0.0, 0.5))
  world.add_shape_box(body, hx=0.1, hy=0.1, hz=0.1, cfg=newton.ModelBuilder.ShapeConfig(is_visible=False))
  world.add_shape_sphere(body, radius=0.2)
  model = _finalize([world, world])
  every = rw_newton.Options(shapes=range(model.shape_count))
  host = rw_newton.load(model, adapter=every)
  assert host.ninstance == 2
  assert rw.upload(host, model.device, binding=rw_newton.binding(host, model, adapter=every)).ninstance == 2
  with pytest.raises(ValueError, match="bind with the `shapes` and merge_worlds the scene was built with"):
    rw_newton.binding(host, model)


def test_body_quaternions_are_normalised():
  """A non-unit simulator quaternion poses by the rotation it stands for; a zero one stays NaN."""
  model = _finalize([_box_world(half=0.1)])
  r = _poses_only(_gpu(model), 1)
  state = model.state()
  q = state.body_q.numpy()
  unit = np.array([0.0, 0.0, np.sin(0.4), np.cos(0.4)], np.float32)
  q[0, 3:] = 3.0 * unit
  state.body_q.assign(q)
  r.render(state)
  expected = np.array(wp.quat_to_matrix(wp.quatf(*unit.tolist())), np.float32).reshape(3, 3)
  np.testing.assert_allclose(required(r.poses).rot.numpy()[0, 0], expected, atol=1e-6)
  q[0, 3:] = 0.0
  state.body_q.assign(q)
  r.render(state)
  assert np.isnan(required(r.poses).rot.numpy()[0, 0]).all()


def _loaded_executables() -> int:
  """How many module executables Warp holds for raywarp's modules (a recompile adds one)."""
  return sum(len(wp.get_module(name).execs) for name in list(sys.modules) if name.startswith("raywarp"))


def test_worlds_render_their_own_shape_colors():
  """Each world shows its own `shape_color`, re-read on every render with no recompile."""
  want = np.array([[0.9, 0.1, 0.1], [0.1, 0.1, 0.9]])
  model = _finalize([_box_world((0.9, 0.1, 0.1)), _box_world((0.1, 0.1, 0.9))])
  gpu = rw_newton.scene(model)
  assert gpu.report.dropped.get("newton.shape_color(per world: world 0's shown)", 0) == 0
  r = _above(gpu, 2, "albedo")
  state = model.state()
  np.testing.assert_allclose(_centre(r.render(state).albedo), srgb_to_linear(want), atol=1e-4)
  features, executables = r.features, _loaded_executables()
  colors = model.shape_color.numpy()
  colors[1] = want[1] = (0.1, 0.8, 0.1)  # world 1's box turns green
  model.shape_color.assign(colors)
  np.testing.assert_allclose(_centre(r.render(state).albedo), srgb_to_linear(want), atol=1e-4)
  assert r.features is features and _loaded_executables() == executables


def test_world_colors_off_keeps_world_0s_and_reports_it():
  """`Options(world_colors=False)` (Isaac Lab colors per world itself) reports the difference."""
  model = _finalize([_box_world((1.0, 0.0, 0.0)), _box_world((0.0, 0.0, 1.0))])
  adapter = rw_newton.Options(world_colors=False)
  gpu = rw_newton.scene(model, adapter=adapter)
  assert gpu.report.dropped["newton.shape_color(per world: world 0's shown)"] == 1
  assert build.WORLD_COLORS_META not in rw_newton.load(model, adapter=adapter).meta


def test_renders_the_bodies_newtons_mujoco_solver_steps():
  """Boxes dropped by Newton's SolverMuJoCo from another height in each world land on the ground."""
  scene = newton.ModelBuilder()
  scene.add_ground_plane()
  model = _finalize([_box_world(half=0.2, z=1.0), _box_world(half=0.2, z=1.0)], scene)
  s0, s1, control = model.state(), model.state(), model.control()
  q = s0.joint_q.numpy().reshape(2, 7)  # what the solver steps from
  q[1, 2] = 1.5
  s0.joint_q.assign(q.reshape(-1))
  newton.eval_fk(model, s0.joint_q, s0.joint_qd, s0)
  r = _above(_gpu(model), 2, "depth")
  np.testing.assert_allclose(4.0 - _centre(r.render(s0).depth), (1.2, 1.7), atol=1e-3)
  solver = newton.solvers.SolverMuJoCo(model)
  for _ in range(300):  # 1.5 s
    solver.step(s0, s1, control, None, 0.005)
    s0, s1 = s1, s0
  np.testing.assert_allclose(4.0 - _centre(r.render(s0).depth), 0.4, atol=0.02)


def test_a_gaussian_raises_unless_accepted():
  """A visible shape raywarp does not draw raises with its name; accepted, hidden or not selected,
  the scene loads."""
  gaussian = "newton.shape_type:GAUSSIAN"

  def model(*, visible: bool) -> newton.Model:
    builder = newton.ModelBuilder()
    builder.add_shape_sphere(-1, radius=0.5)
    splat = newton.Gaussian(np.zeros((1, 3), np.float32))
    cfg = newton.ModelBuilder.ShapeConfig(is_visible=visible)
    builder.add_shape_gaussian(-1, gaussian=splat, label="statue", cfg=cfg)
    return builder.finalize(device="cpu")

  shown = model(visible=True)
  with pytest.raises(ValueError, match=r"1 shape.*statue \(GAUSSIAN\).*missing_files=\"report\""):
    rw_newton.scene(shown)
  host = rw_newton.load(shown, options=rw.SceneOptions(missing_files="report"))
  assert host.ninstance == 1 and host.report.dropped[gaussian] == 1
  assert host.report.examples[gaussian] == "statue"
  assert rw_newton.load(shown, adapter=rw_newton.Options(shapes=[0])).ninstance == 1
  # The headless viewer loads every shape, the hidden ones too.
  host = rw_newton.load(model(visible=False), adapter=rw_newton.Options(shapes=range(2)))
  assert host.ninstance == 1 and host.report.dropped[gaussian] == 1
