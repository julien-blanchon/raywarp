"""Contact AO of the dynamic objects (`shade/ao/contact.py`): box / sphere proxies of the
per-world instances darken the static scenery's indirect light around them, deterministically; the
dynamic objects themselves and a scene without per-world instances are left as they are."""

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco
from raywarp.core.shade.ao import contact

_XML = """
<mujoco>
  <worldbody>
    <geom name="floor" type="plane" size="2 2 0.1" rgba="0.6 0.6 0.6 1"/>
    {body}
    <camera name="cam" pos="0 -0.9 0.7" xyaxes="1 0 0 0 0.6 0.8" fovy="40"/>
  </worldbody>
</mujoco>
"""
_CUBE = (
  '<body name="cube" pos="0 0 0.1"><freejoint/><geom name="cube" type="box" size="0.1 0.1 0.1" rgba="0.8 0.2 0.2 1"/></body>'
)
_STATIC = '<geom name="cube" type="box" size="0.1 0.1 0.1" pos="0 0 0.1" rgba="0.8 0.2 0.2 1"/>'
# A capsule lying on the floor: its own surface is inside its round proxy, never darkened by it.
_CAPSULE = '<body name="cube" pos="0 0 0.08" euler="0 90 20"><freejoint/><geom type="capsule" size="0.08 0.15"/></body>'
_SIZE = 64


def _render(body: str, ao: float, *, hidden: bool = False) -> tuple[np.ndarray, np.ndarray]:
  """(rgb, segmentation) of the floor and a cube under a uniform grey environment (indirect
  light only), at contact AO strength `ao`; `hidden`: the cube hidden in the world
  (`PerWorld.visible`)."""
  return _render_xml(_XML.format(body=body), ao, hidden=hidden)


def _render_xml(xml: str, ao: float, *, hidden: bool = False) -> tuple[np.ndarray, np.ndarray]:
  """`_render` of a whole MJCF model."""
  mjm = mujoco.MjModel.from_xml_string(xml)
  m = mjw.put_model(mjm)
  d = mjw.make_data(mjm, nworld=1)
  mjw.forward(m, d)
  sky = np.full((32, 64, 3), 0.18, np.float32)
  scene = rw.integrations.mujoco.scene(mjm, m, d, lighting=rw.Lighting(envmap=sky, replace=True))
  settings = rw.RenderSettings().replace(outputs=rw.Outputs.of("rgb", "seg"), **{"lighting.contact_ao": ao})
  per_world = rw.PerWorld(visible=["cube"]) if hidden else None
  with rw.Renderer(scene, nworld=1, cameras="cam", resolution=(_SIZE, _SIZE), settings=settings, per_world=per_world) as r:
    if hidden:
      r.per_world.columns("instance.visible", "cube").assign(np.zeros((1, 1), np.int32))
    r.render(d)
    assert r.outputs.rgb is not None and r.outputs.seg is not None
    return r.outputs.rgb.numpy()[0, 0, ..., :3].astype(np.float64), r.outputs.seg.numpy()[0, 0]


@pytest.fixture(scope="module")
def cube() -> dict[float, tuple[np.ndarray, np.ndarray]]:
  with wp.ScopedDevice("cpu"):
    return {ao: _render(_CUBE, ao) for ao in (0.0, 1.0)}


def test_floor_darkens_around_a_dynamic_cube_and_the_cube_is_left_as_it_is(cube):
  (off, seg), (on, _) = cube[0.0], cube[1.0]
  cube_id = int(seg[_SIZE // 2, _SIZE // 2])
  is_cube = seg == cube_id
  np.testing.assert_array_equal(on[is_cube], off[is_cube])
  floor = ~is_cube
  ratio = on.sum(axis=2)[floor] / np.maximum(off.sum(axis=2)[floor], 1e-6)
  assert ratio.max() <= 1.0 + 1e-9
  # Next to the cube the floor loses a good part of its indirect light, far away nothing.
  rows, cols = np.nonzero(is_cube)
  below = (rows.max() + 2, int(cols.mean()))
  assert on[below].sum() < 0.85 * off[below].sum()
  np.testing.assert_allclose(on[0, 0], off[0, 0], atol=1.0)


def test_contact_ao_is_deterministic(cube):
  with wp.ScopedDevice("cpu"):
    again, _ = _render(_CUBE, 1.0)
  np.testing.assert_array_equal(again, cube[1.0][0])


def test_static_scenery_gets_no_proxy_occlusion():
  """A cube that is not per world (shared, static) has no proxy: the GI's occlusion is its."""
  with wp.ScopedDevice("cpu"):
    off, _ = _render(_STATIC, 0.0)
    on, _ = _render(_STATIC, 1.0)
  np.testing.assert_array_equal(on, off)


def test_a_round_proxy_leaves_its_own_surface_alone():
  """A capsule's surface lies inside its round proxy (the true shape, not the area-equal box the
  form factor uses): it is not darkened, the floor next to it is."""
  with wp.ScopedDevice("cpu"):
    off, seg = _render(_CAPSULE, 0.0)
    on, _ = _render(_CAPSULE, 1.0)
  capsule = seg == int(seg[_SIZE // 2, _SIZE // 2])
  np.testing.assert_array_equal(on[capsule], off[capsule])
  assert on[~capsule].sum() < off[~capsule].sum()


def test_a_hidden_instance_casts_no_occlusion():
  with wp.ScopedDevice("cpu"):
    off, _ = _render(_CUBE, 0.0, hidden=True)
    on, _ = _render(_CUBE, 1.0, hidden=True)
  np.testing.assert_array_equal(on, off)


def _sphere_points(n: int = 400) -> np.ndarray:
  """(n, 3) points of the unit sphere (spherical Fibonacci)."""
  i = np.arange(n) + 0.5
  z = 1.0 - 2.0 * i / n
  phi = np.pi * (3.0 - np.sqrt(5.0)) * i
  r = np.sqrt(1.0 - z * z)
  return np.stack([r * np.cos(phi), r * np.sin(phi), z], -1)


def test_round_meshes_tell_round_shapes_from_boxes():
  cube = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)], np.float64) * np.array((0.3, 0.1, 0.2))
  angle = np.linspace(0.0, 2.0 * np.pi, 48, endpoint=False)
  rim = np.stack([np.cos(angle), np.sin(angle)], -1)
  cylinder = np.concatenate([np.c_[rim, np.full(48, z)] for z in (-1.0, 1.0)])
  flat = np.c_[rim, np.zeros(48)]
  flags = contact.round_meshes([_sphere_points() * np.array((0.05, 0.08, 0.03)), cube, cylinder, flat, np.zeros((0, 3))])
  np.testing.assert_array_equal(flags, [1, 0, 1, 0, 0])


def test_a_round_mesh_occludes_a_disc_not_its_box():
  """A sphere mesh resting on the floor, seen from above: the floor's occlusion is the same at
  every azimuth (its proxy is the inscribed ellipsoid). A box proxy would leave the floor under its
  corners unoccluded (inside the box) and darken it along the axes: a rectangle."""
  points = " ".join(f"{v:.5f}" for v in (_sphere_points() * 0.1).ravel())
  xml = _XML.replace("<worldbody>", f'<asset><mesh name="ball" vertex="{points}"/></asset><worldbody>').replace(
    'pos="0 -0.9 0.7" xyaxes="1 0 0 0 0.6 0.8"', 'pos="0 0 0.8" xyaxes="1 0 0 0 1 0"'
  )
  body = '<body name="ball" pos="0 0 0.1"><freejoint/><geom name="cube" type="mesh" mesh="ball"/></body>'
  with wp.ScopedDevice("cpu"):
    off, seg = _render_xml(xml.format(body=body), 0.0)
    on, _ = _render_xml(xml.format(body=body), 1.0)
  ratio = on.sum(axis=2) / np.maximum(off.sum(axis=2), 1e-6)
  # Floor pixels at 1.2 radii from the centre (outside the ball's silhouette, inside its box's
  # corners on the diagonals): along the axes and along the diagonals.
  c, px = (_SIZE - 1) / 2.0, _SIZE / (2.0 * 0.8 * np.tan(np.radians(20.0)))  # pixels per metre at the floor
  r = 1.2 * 0.1 * px
  axes = [ratio[round(c + dy * r), round(c + dx * r)] for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1))]
  diag = [
    ratio[round(c + dy * r / np.sqrt(2)), round(c + dx * r / np.sqrt(2))] for dx, dy in ((1, 1), (-1, 1), (1, -1), (-1, -1))
  ]
  assert max(axes) < 0.97 and max(diag) < 0.97  # darkened all round
  assert abs(float(np.mean(np.asarray(axes))) - float(np.mean(np.asarray(diag)))) < 0.03
  assert seg is not None


def test_box_occlusion_clips_below_tangent_plane():
  """`contact.box_occlusion` clips box faces to the upper hemisphere (`z >= 0` tangent plane) so a
  box straddling the horizon matches Monte Carlo hemisphere integration instead of over- or
  under-occluding."""

  @wp.kernel
  def _eval_box(out: wp.array[float]):
    # Box centered at origin with half=(0.15, 0.25, 0.2), seen from p=(-0.35, 0, 0) (so the box
    # straddles the z = 0 tangent plane half above and half below).
    out[0] = contact.box_occlusion(wp.vec3(-0.35, 0.0, 0.0), wp.vec3(0.0, 0.0, 1.0), wp.vec3(0.15, 0.25, 0.2))

  out = wp.zeros(1, dtype=float, device="cpu")
  wp.launch(_eval_box, dim=1, inputs=[], outputs=[out], device="cpu")
  got = float(out.numpy()[0])

  # Independent cosine-weighted hemisphere Monte Carlo ground truth for the exact same box.
  rng = np.random.default_rng(42)
  u1, u2 = rng.random(200_000), rng.random(200_000)
  r = np.sqrt(u1)
  phi = 2.0 * np.pi * u2
  d = np.stack([r * np.cos(phi), r * np.sin(phi), np.sqrt(np.maximum(0.0, 1.0 - u1))], axis=-1)
  bmin, bmax = np.array([0.2, -0.25, -0.2]), np.array([0.5, 0.25, 0.2])
  inv = np.where(np.abs(d) > 1e-12, 1.0 / np.where(np.abs(d) > 1e-12, d, 1.0), np.inf)
  t0, t1 = bmin * inv, bmax * inv
  tmin = np.maximum(np.minimum(t0, t1).max(axis=-1), 0.0)
  tmax = np.minimum(np.maximum(t0, t1).min(axis=-1), np.inf)
  mc = float(np.mean((tmax > tmin) & (tmax > 0.0)))
  assert abs(got - mc) < 0.01, (got, mc)


def test_contact_ao_respects_no_shadow_and_orthographic_camera():
  """Contact AO skips `NO_SHADOW` instances and works under orthographic projection (using actual
  camera projection instead of hardcoded pinhole `tan(fovy/2)`)."""

  def _run(*, cast_shadow: bool, ortho: bool) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    b = rw.SceneBuilder()
    floor_m = b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6), specular_weight=0.0, specular_roughness=1.0))
    cube_m = b.add_material(rw.Material(base_color=(0.8, 0.2, 0.2), specular_weight=0.0, specular_roughness=1.0))
    b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=floor_m)
    flags = int(rw.scene.InstanceFlags.DEFAULT) if cast_shadow else 0
    b.add_instance(
      "box", size=(0.1, 0.1, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 0.1]], material=cube_m, path="dyn", flags=flags
    )
    b.add_environment(rw.scene.EnvironmentLight(intensity=0.5))
    cam = rw.CameraSpec(projection="orthographic", fovy=0.8) if ortho else rw.CameraSpec(fovy=40.0)
    pose = np.array([[[0.0, -0.9, 0.7, 0.42261826, 0.0, 0.0, 0.90630779]]], np.float32)
    imgs = []
    seg_out = np.zeros((1, 1), np.int32)
    for ao in (0.0, 1.0):
      cfg = rw.RenderSettings(
        outputs=rw.Outputs.of("rgb", "seg"),
        gi=rw.settings.GI(enabled=False),
        lighting=rw.settings.Lights(camera_light=False, contact_ao=ao),
        performance=rw.settings.Performance(traversal="software"),
      )
      r = rw.Renderer(
        rw.upload(b.build(), "cpu"),
        nworld=1,
        cameras=[cam],
        resolution=(48, 48),
        settings=cfg,
        per_world=rw.PerWorld(pose=["dyn"]),
      )
      try:
        r.camera_pose.assign(pose)
        r.render()
        assert r.outputs.rgb is not None and r.outputs.seg is not None
        imgs.append(r.outputs.rgb.numpy()[0, 0, ..., :3].astype(np.float64))
        seg_out = r.outputs.seg.numpy()[0, 0].copy()
      finally:
        r.close()
    return imgs[0], imgs[1], seg_out

  # NO_SHADOW dynamic instance casts zero contact AO.
  off_ns, on_ns, _ = _run(cast_shadow=False, ortho=False)
  np.testing.assert_array_equal(on_ns, off_ns)

  # Orthographic camera properly darkens the floor next to the dynamic cube.
  off_o, on_o, seg_o = _run(cast_shadow=True, ortho=True)
  is_cube = seg_o == int(seg_o[24, 24])
  np.testing.assert_array_equal(on_o[is_cube], off_o[is_cube])
  rows, cols = np.nonzero(is_cube)
  below = (int(rows.max()) + 2, int(cols.mean()))
  assert on_o[below].sum() < 0.88 * off_o[below].sum()


@pytest.mark.parametrize("aa", ["none", "taa"])
def test_the_contact_shadow_takes_the_same_light_with_and_without_a_sun(aa: str) -> None:
  """Only ambient light is darkened: a sun adds light and no darkening. A share guessed from the
  brightness took up to half of the sunlight."""

  def floor(ao: float, sun: float) -> tuple[np.ndarray, np.ndarray]:
    """The displayed image, linear, and the segmentation, from above."""
    b = rw.SceneBuilder()
    grey = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_weight=0.0, specular_roughness=1.0))
    b.add_instance("box", size=(2.0, 2.0, 0.05), xform=np.c_[np.eye(3), [0.0, 0.0, -0.05]], material=grey)
    b.add_instance("box", size=(0.1, 0.1, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, 0.13]], material=grey, path="box")
    if sun > 0.0:
      b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=sun, angle=0.5, shadow_enable=False))
    b.add_environment(rw.scene.EnvironmentLight(intensity=0.5))
    settings = rw.RenderSettings().replace(
      {"gi.enabled": False, "exposure.mode": "manual", "exposure.ev100": 0.0, "aa.mode": aa, "lighting.contact_ao": ao},
      outputs=rw.Outputs(rgb=rw.settings.ColorOutput(channels=3, planar=True, dtype="float16"), seg=rw.settings.IdOutput()),
    )
    scene, per_world = rw.upload(b.build(), "cpu"), rw.PerWorld(pose=["box"])
    cameras = [rw.CameraSpec(fovy=40.0)]
    with rw.Renderer(scene, nworld=1, cameras=cameras, resolution=(64, 64), settings=settings, per_world=per_world) as r:
      r.camera_pose.assign(np.array([[[0.0, 0.0, 1.5, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      for _ in range(4):
        r.render()
      assert r.outputs.rgb is not None and r.outputs.seg is not None
      srgb, seg = r.outputs.rgb.numpy()[0].astype(np.float64), r.outputs.seg.numpy()[0, 0].copy()
    return np.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4), seg

  (dark, seg), (dark_ao, _) = floor(0.0, 0.0), floor(1.0, 0.0)
  (lit, _), (lit_ao, _) = floor(0.0, 1.0), floor(1.0, 1.0)
  beside = (seg == seg[0, 0]) & (dark - dark_ao > 0.02).all(0)
  assert beside.sum() > 50
  # Within the display curve's straight part; the antialiasing averages compressed colours.
  assert dark_ao[:, beside].min() > 0.08 and lit[:, beside].max() < 0.7 and (lit - dark)[:, beside].min() > 0.1
  np.testing.assert_allclose(
    (lit - lit_ao)[:, beside], (dark - dark_ao)[:, beside], rtol=0.03 if aa == "none" else 0.1, atol=1e-3
  )


def test_a_mesh_that_does_not_fill_its_box_casts_no_contact_shadow() -> None:
  """Sixty small loose leaves (a flower, a net) hide little of the sky: the floor under them stays
  as it is, where a box of their size darkens it."""
  rng = np.random.default_rng(0)
  leaves = rng.uniform(-0.1, 0.1, (60, 1, 3)) + rng.normal(size=(60, 3, 3)) * 0.006
  box = np.array([[x, y, z] for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]) * 0.1
  sides = "0 1 3 0 3 2 4 6 7 4 7 5 0 4 5 0 5 1 2 3 7 2 7 6 0 2 6 0 6 4 1 5 7 1 7 3"
  darkened = []
  with wp.ScopedDevice("cpu"):
    for points, faces in ((leaves, " ".join(map(str, range(180)))), (box, sides)):
      vertex = " ".join(f"{v:.5f}" for v in points.ravel())
      asset = f'<asset><mesh name="m" inertia="shell" vertex="{vertex}" face="{faces}"/></asset><worldbody>'
      body = '<body name="cube" pos="0 0 0.12"><freejoint/><geom type="mesh" mesh="m"/></body>'
      xml = _XML.replace("<worldbody>", asset).format(body=body)
      (off, _), (on, _) = _render_xml(xml, 0.0), _render_xml(xml, 1.0)
      darkened.append(float((off - on).max()))
  assert darkened[0] == 0.0 and darkened[1] > 20.0


def test_the_parts_of_an_object_are_judged_together() -> None:
  """A solid ball in thirty parts, one a material, each a few loose triangles over the ball: no
  part fills its proxy, the object does, so its parts keep theirs. With other names or places, each
  is an object of its own and has none."""
  turn, tilt = np.meshgrid(np.linspace(0.0, 2.0 * np.pi, 21), np.linspace(0.0, np.pi, 21))
  points = (
    np.stack([np.sin(tilt) * np.cos(turn), np.sin(tilt) * np.sin(turn), np.cos(tilt)], -1).reshape(-1, 3).astype(np.float32)
  )
  a = (np.arange(20)[:, None] * 21 + np.arange(20)).ravel()
  quads = np.stack([a, a + 21, a + 22, a, a + 22, a + 1], -1).reshape(-1, 3)
  faces = quads[np.random.default_rng(0).permutation(len(quads))]
  for names, step, kept in (
    (["ball"] * 30, 0.0, True),
    ([f"p{i}" for i in range(30)], 0.0, False),
    (["ball"] * 30, 3.0, False),
  ):
    b = rw.SceneBuilder()
    for i, name in enumerate(names):
      xform = np.eye(4)[:3].copy()
      xform[0, 3] = step * i
      b.add_instance(
        "mesh", mesh=b.add_mesh(points, faces[i::30]), xform=xform, material=b.add_material(rw.Material()), path=name
      )
    scene = rw.upload(b.build().with_lighting(rw.Lighting(envmap=np.full((8, 16, 3), 0.15, np.float32))), device="cpu")
    settings = rw.RenderSettings().replace({"lighting.contact_ao": 1.0})
    per_world = rw.PerWorld(pose=sorted(set(names)))
    with rw.Renderer(
      scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(16, 16), settings=settings, per_world=per_world
    ) as r:
      assert r._display.proxies is not None
      half = r._display.proxies._mesh_boxes[1].numpy()
    assert (half.max(axis=1) > 0.0).all() == kept and (half.max(axis=1) > 0.0).any() == kept


def test_a_moving_object_takes_its_contact_shadow_along() -> None:
  """The light is darkened before the history blends it: where the cube stood, the image is the one
  without contact occlusion as soon as without it."""

  def images(ao: float) -> list[np.ndarray]:
    mjm = mujoco.MjModel.from_xml_string(_XML.format(body=_CUBE))
    m, d = mjw.put_model(mjm), mjw.make_data(mjm, nworld=1)
    mjw.forward(m, d)
    sky = np.full((32, 64, 3), 0.18, np.float32)
    scene = rw.integrations.mujoco.scene(mjm, m, d, lighting=rw.Lighting(envmap=sky, replace=True))
    settings = rw.RenderSettings().replace(
      {"aa.mode": "taa", "exposure.mode": "manual", "lighting.contact_ao": ao}, outputs=rw.Outputs.of("rgb")
    )
    shown = []
    with rw.Renderer(scene, nworld=1, cameras="cam", resolution=(_SIZE, _SIZE), settings=settings) as r:
      for x in [-0.12] * 12 + [0.24] * 8:
        d.qpos.assign(np.array([[x, 0.0, 0.1, 1.0, 0.0, 0.0, 0.0]], np.float32))
        mjw.forward(m, d)
        r.render(d)
        assert r.outputs.rgb is not None
        shown.append(r.outputs.rgb.numpy()[0, 0, ..., :3].astype(int))
    return shown

  with wp.ScopedDevice("cpu"):
    off, on = images(0.0), images(1.0)
  darker = [(a - b).max(-1) for a, b in zip(off, on, strict=True)]
  left = (darker[11] > 10) & (darker[-1] <= 1)  # in the contact shadow before the move, not after it
  assert left.sum() > 60
  # Over nine tenths of it gone in the second frame after the move.
  assert darker[11][left].max() > 25 and darker[13][left].max() <= 3 and darker[13][left].mean() < 1.0


def test_the_ambient_light_is_kept_only_for_moving_objects() -> None:
  """Without a moving object, or with contact occlusion off, the render has no buffer to write."""
  with wp.ScopedDevice("cpu"):
    for body, ao, kept in ((_CUBE, 1.0, True), (_CUBE, 0.0, False), (_STATIC, 1.0, False)):
      mjm = mujoco.MjModel.from_xml_string(_XML.format(body=body))
      m, d = mjw.put_model(mjm), mjw.make_data(mjm, nworld=2)
      settings = rw.RenderSettings().replace({"lighting.contact_ao": ao})
      with rw.Renderer(
        rw.integrations.mujoco.scene(mjm, m, d), nworld=2, cameras="cam", resolution=(8, 6), settings=settings
      ) as r:
        ambient = r._display.ambient
        assert (ambient is not None) == kept
        assert ambient is None or (ambient.dtype, ambient.shape) == (wp.float16, (2, 48))


def test_a_flat_movable_mesh_does_not_darken_itself() -> None:
  """A sheet has no thickness, so its proxy's 2 % margin is nothing: rounding of the depth put its
  own pixels under it, and a third of them turned black."""
  images = []
  pose = np.array([[[0.4, -2.0, 1.6, 0.4305111, 0.0, 0.0, 0.9025853]]], np.float32)
  for ao in (0.0, 1.0):
    b = rw.SceneBuilder()
    mesh = b.add_mesh(np.array([[-0.9, -0.9, 0], [0.9, -0.9, 0], [0.9, 0.9, 0], [-0.9, 0.9, 0]]), [[0, 1, 2], [0, 2, 3]])
    xform = np.eye(4)[:3].copy()
    xform[:, 3] = 0.4, -0.5, 0.25
    b.add_instance(
      "mesh", mesh=mesh, xform=xform, material=b.add_material(rw.Material(base_color=(0.6, 0.6, 0.6))), path="sheet"
    )
    scene = rw.upload(b.build().with_lighting(rw.Lighting(envmap=np.full((8, 16, 3), 0.15, np.float32))), device="cpu")
    settings = rw.RenderSettings().replace(
      {"gi.enabled": False, "aa.mode": "none", "exposure.mode": "manual", "lighting.contact_ao": ao},
      outputs=rw.Outputs.of("rgb", "seg"),
    )
    per_world = rw.PerWorld(pose=["sheet"])
    cameras = [rw.CameraSpec(fovy=50.0)]
    with rw.Renderer(scene, nworld=1, cameras=cameras, resolution=(64, 48), settings=settings, per_world=per_world) as r:
      r.camera_pose.assign(pose)
      r.render()
      assert r.outputs.rgb is not None and r.outputs.seg is not None
      images.append((r.outputs.rgb.numpy()[0, 0].astype(int), r.outputs.seg.numpy()[0, 0] >= 0))
  (off, hit), (on, _) = images
  assert hit.sum() > 300
  assert np.abs(on - off)[hit].max() <= 1


@wp.kernel
def _box_kernel(p: wp.array[wp.vec3], n: wp.array[wp.vec3], half: wp.array[wp.vec3], out: wp.array[float]):
  i = wp.tid()
  out[i] = contact.box_occlusion(p[i], wp.normalize(n[i]), half[i])


def _box(p: np.ndarray, n: np.ndarray, half: np.ndarray) -> np.ndarray:
  inputs = [wp.array(np.broadcast_to(v, p.shape).astype(np.float32), dtype=wp.vec3, device="cpu") for v in (p, n, half)]
  out = wp.zeros(len(p), dtype=float, device="cpu")
  wp.launch(_box_kernel, len(p), [*inputs, out], device="cpu")
  return out.numpy()


def test_a_box_on_the_floor_occludes_the_same_whatever_the_rounding_of_the_normal() -> None:
  """The lower edges lie in the point's horizon: rounding made them cross it several times, and 1 %
  of the floor around a resting box lost its contact shadow (bright dots) or got one too many."""
  rng = np.random.default_rng(0)
  angle, radius = rng.uniform(0, 2 * np.pi, 20000), rng.uniform(0.3, 0.6, 20000)
  p = np.stack([radius * np.cos(angle), radius * np.sin(angle), np.full(20000, -0.2)], 1)
  up, half = np.array([0.0, 0.0, 1.0]), np.array([0.2, 0.2, 0.2])
  exact = _box(p, up, half)
  for noise in (1e-6, 1e-5, 1e-3):
    rounded = _box(p, up + rng.uniform(-noise, noise, p.shape), half)
    assert np.abs(rounded - exact).max() < 2e-3 + 2 * noise


def test_box_occlusion_is_the_share_of_the_cosine_lobe_the_box_covers() -> None:
  """Against rays, for points and normals all around boxes of every shape."""
  rng = np.random.default_rng(1)
  half = 10 ** rng.uniform(-2, 0, (400, 3))
  q = rng.normal(size=(400, 3))
  p = q / np.abs(q).max(1, keepdims=True) * half * rng.uniform(1.02, 3, (400, 1))
  n = rng.normal(size=(400, 3))
  n /= np.linalg.norm(n, axis=1, keepdims=True)
  ball = rng.normal(size=(40000, 3))
  ball /= np.linalg.norm(ball, axis=1, keepdims=True)
  got = _box(p, n, half)
  for i in range(400):
    d = ball + n[i]  # cosine-distributed about n
    with np.errstate(divide="ignore", invalid="ignore"):
      t0, t1 = (-half[i] - p[i]) / d, (half[i] - p[i]) / d
    covered = np.maximum(np.minimum(t0, t1).max(1), 0.0) < np.maximum(t0, t1).min(1)
    assert abs(got[i] - covered.mean()) < 0.015, (p[i], n[i], half[i])


@pytest.mark.parametrize("aa", ["none", "taa"])
@pytest.mark.parametrize("kind", ["box", "cylinder"])
def test_the_contact_shadow_reaches_the_foot_of_a_standing_object(kind: str, aa: str) -> None:
  """No floor pixel beside the object keeps its light: a margin of 2 % of the object left a light
  line, and the corners of a cylinder's box outside the cylinder were lit with black dots. So did
  the ground's normal, taken from the object's face, and the display's interpolation with the open
  pixels on the object. The object's own foot stays as it is: that interpolation darkened it."""
  images = []
  for ao in (0.0, 1.0):
    b = rw.SceneBuilder()
    down, up = np.eye(4)[:3].copy(), np.eye(4)[:3].copy()
    down[2, 3], up[2, 3] = -0.1, 0.2
    b.add_instance("box", size=(2.0, 2.0, 0.1), xform=down, path="floor")
    b.add_instance(kind, size=(0.2, 0.2, 0.2 if kind == "box" else 0.0), xform=up, path="object")
    scene = rw.upload(b.build().with_lighting(rw.Lighting(envmap=np.full((8, 16, 3), 0.2, np.float32))), device="cpu")
    settings = rw.RenderSettings().replace(
      {"gi.enabled": False, "aa.mode": aa, "exposure.mode": "manual", "lighting.contact_ao": ao},
      outputs=rw.Outputs.of("rgb", "position"),
    )
    per_world = rw.PerWorld(pose=["object"])
    cameras = [rw.CameraSpec(fovy=20.0)]
    with rw.Renderer(scene, nworld=1, cameras=cameras, resolution=(320, 200), settings=settings, per_world=per_world) as r:
      # From (0, -2, 1.6), looking down at the front foot of the object.
      r.camera_pose.assign(np.array([[[0.0, -2.0, 1.6, 0.4146932, 0.0, 0.0, 0.9099613]]], np.float32))
      for _ in range(8 if aa == "taa" else 1):
        r.render()
      assert r.outputs.rgb is not None and r.outputs.position is not None
      images.append(
        (r.outputs.rgb.numpy()[0, 0, ..., :3].astype(float).sum(-1), r.outputs.position.numpy()[0, 0].astype(float))
      )
  (off, position), (on, _) = images
  x, y, z = np.moveaxis(position, -1, 0)
  gap = (np.maximum(np.abs(x), np.abs(y)) if kind == "box" else np.hypot(x, y)) - 0.2
  beside = (np.abs(z) < 1e-4) & (gap > 0.0025) & (gap < 0.02) & (y < 0)
  left = on[beside] / off[beside]
  assert beside.sum() > 300
  assert left.max() < 0.9
  assert left.min() > 0.3
  foot = (np.abs(gap) < 1e-3) & (z > 0.004) & (z < 0.03) & (y < -0.15)  # off its outline
  kept = on[foot] / off[foot]
  assert foot.sum() > 200
  assert kept.min() > 0.95


def test_the_contact_shadow_reaches_under_a_ball() -> None:
  """The floor right under a ball is dark: 2 % round the ball counted as the ball."""
  images = []
  for ao in (0.0, 1.0):
    b = rw.SceneBuilder()
    down, up = np.eye(4)[:3].copy(), np.eye(4)[:3].copy()
    down[2, 3], up[2, 3] = -0.1, 0.2
    b.add_instance("box", size=(2.0, 2.0, 0.1), xform=down, path="floor")
    b.add_instance("sphere", size=(0.2, 0.2, 0.2), xform=up, path="ball")
    scene = rw.upload(b.build().with_lighting(rw.Lighting(envmap=np.full((8, 16, 3), 0.2, np.float32))), device="cpu")
    settings = rw.RenderSettings().replace(
      {"gi.enabled": False, "aa.mode": "none", "exposure.mode": "manual", "lighting.contact_ao": ao},
      outputs=rw.Outputs.of("rgb", "position"),
    )
    per_world = rw.PerWorld(pose=["ball"])
    cameras = [rw.CameraSpec(fovy=3.0)]
    with rw.Renderer(scene, nworld=1, cameras=cameras, resolution=(320, 200), settings=settings, per_world=per_world) as r:
      # From (0, -2, 0.4), looking at where it touches the floor, which shows up to 2 cm from there.
      r.camera_pose.assign(np.array([[[0.0, -2.0, 0.4, 0.633969, 0.0, 0.0, 0.773358]]], np.float32))
      r.render()
      assert r.outputs.rgb is not None and r.outputs.position is not None
      images.append((r.outputs.rgb.numpy()[0, 0, ..., :3].astype(float).sum(-1), r.outputs.position.numpy()[0, 0]))
  (off, position), (on, _) = images
  x, y, z = np.moveaxis(position, -1, 0)
  under = (np.abs(z) < 1e-4) & (np.hypot(x, y) < 0.036) & (y < 0)
  assert under.sum() > 100
  assert (on[under] / off[under]).max() < 0.3
  ball = np.abs(np.sqrt(x**2 + y**2 + (z - 0.2) ** 2) - 0.2) < 1e-3
  np.testing.assert_array_equal(on[ball & (z > 0.01)], off[ball & (z > 0.01)])


@pytest.mark.parametrize("scale", [1.0, 0.7])
def test_the_display_skips_only_tiles_without_occlusion(monkeypatch: pytest.MonkeyPatch, scale: float) -> None:
  """The image is the same when every tile is marked as occluded, though not all are."""
  mjm = mujoco.MjModel.from_xml_string(_XML.format(body=_CUBE))
  marked = []

  def images(mark_all: bool) -> np.ndarray:
    run = contact.run_half_res_vis

    def marking(*args) -> None:
      run(*args)
      occlusion, occluded = args[-3], args[-2]
      code = occlusion.numpy()
      occlusion.assign(np.where(code > 15, 16 * contact.LEVELS + (code & 15), code).astype(np.uint16))  # a border that shows
      marked.append(occluded.numpy().mean())
      if mark_all:
        occluded.fill_(1)

    m = mjw.put_model(mjm)
    d = mjw.make_data(mjm, nworld=1)
    mjw.forward(m, d)
    scene = rw.integrations.mujoco.scene(
      mjm, m, d, lighting=rw.Lighting(envmap=np.full((32, 64, 3), 0.18, np.float32), replace=True)
    )
    settings = rw.RenderSettings().replace(
      outputs=rw.Outputs.of("rgb"), **{"lighting.contact_ao": 1.0, "aa.mode": "taa", "aa.scale": scale}
    )
    with (
      monkeypatch.context() as patch,
      rw.Renderer(scene, nworld=1, cameras="cam", resolution=(150, 110), settings=settings) as r,
    ):
      patch.setattr(contact, "run_half_res_vis", marking)
      out = []
      for seed in range(60):  # the shadow's border moves over the tiles' borders
        d.qpos.assign(np.array([[0.006 * seed - 0.2, 0.2 - 0.005 * seed, 0.1, 1, 0, 0, 0]], np.float32))
        mjw.forward(m, d)
        r.render(d, seed=seed)
        assert r.outputs.rgb is not None
        out.append(r.outputs.rgb.numpy())
      return np.stack(out)

  with wp.ScopedDevice("cpu"):
    skipped, full = images(mark_all=False), images(mark_all=True)
  # A tile of open pixels interpolates to 1 but for its rounding.
  np.testing.assert_allclose(skipped.astype(int), full.astype(int), atol=1, rtol=0)
  assert 0.0 < min(marked) < 0.6


def _references(device: str, traversal: str) -> tuple[np.ndarray, np.ndarray]:
  """The worlds' references after a frame of a cube that lies elsewhere in each of three worlds, and
  the (world, floor and cube) positions."""
  mjm = mujoco.MjModel.from_xml_string(_XML.format(body=_CUBE))
  with wp.ScopedDevice(device):
    m, d = mjw.put_model(mjm), mjw.make_data(mjm, nworld=3)
    d.qpos.assign(np.array([[x, 0.1, 0.2, 1, 0, 0, 0] for x in (0.0, 3.0, -40.0)], np.float32))
    mjw.forward(m, d)
    settings = rw.RenderSettings().replace({"lighting.contact_ao": 1.0, "performance.traversal": traversal})
    with rw.Renderer(
      rw.integrations.mujoco.scene(mjm, m, d), nworld=3, cameras="cam", resolution=(16, 16), settings=settings
    ) as r:
      r.render(d)
      return r._backend.world_references(r.context()).numpy(), d.geom_xpos.numpy()


def test_the_trace_hands_the_contact_occlusion_its_references() -> None:
  """An object the trace leaves out for its distance casts no contact shadow either: the centre of
  the box round the positions in the world's tree, the floor's among them."""
  found, positions = _references("cpu", "software")
  np.testing.assert_allclose(found, positions.mean(1), atol=1e-6)


@pytest.mark.skipif(not wp.is_cuda_available(), reason="OptiX needs a GPU")
def test_optix_hands_the_references_of_its_cells() -> None:
  """OptiX keeps the floor, which all worlds share, out of a world's cell: the cube's position."""
  found, positions = _references("cuda:0", "optix")
  np.testing.assert_allclose(found, positions[:, 1], atol=1e-6)


def test_contact_ao_with_taa_is_the_same_through_every_lens() -> None:
  """A pinhole and an orthographic camera give the same image from the straight cameras' kernel and
  from the one with lens models (a distorted camera beside them), and TAA's half-resolution
  occlusion puts no line on an object that the full resolution does not."""

  def at(x: float, z: float) -> np.ndarray:
    """The pose at (x, 0, z)."""
    pose = np.eye(4, dtype=np.float32)[:3]
    pose[:, 3] = (x, 0.0, z)
    return pose

  b = rw.SceneBuilder()
  b.add_instance("box", size=(3, 3, 0.05), xform=at(0.0, -0.05), path="floor")
  b.add_instance("sphere", size=(0.16, 0.16, 0.16), xform=at(-0.2, 0.16), path="m/ball")
  b.add_instance("cylinder", size=(0.12, 0.2, 0), xform=at(0.2, 0.2), path="m/can")
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.6))
  straight = [rw.CameraSpec(fovy=40.0), rw.CameraSpec(fovy=1.0, projection="orthographic")]
  lens = rw.CameraSpec(fovy=40.0, distortion=(-0.25, 0.08, 0.001, -0.001))
  turn = np.radians(63.0) / 2.0
  pose = [0.0, -1.4, 0.7, np.sin(turn), 0.0, 0.0, np.cos(turn)]

  def images(cameras: list[rw.CameraSpec], aa: str) -> tuple[np.ndarray, np.ndarray]:
    """(rgb, segmentation) of the two straight cameras."""
    s = rw.RenderSettings().replace(
      outputs=rw.Outputs.of("rgb", "seg"), **{"gi.enabled": False, "aa.mode": aa, "lighting.contact_ao": 1.0}
    )
    pw = rw.PerWorld(pose=["m/*"])
    with rw.Renderer(gpu, nworld=1, cameras=cameras, resolution=(128, 96), settings=s, per_world=pw) as r:
      r.camera_pose.assign(np.array([[pose] * len(cameras)], np.float32))
      for k in range(8 if aa == "taa" else 1):
        r.render(seed=k)
      assert r.outputs.rgb is not None and r.outputs.seg is not None
      return r.outputs.rgb.numpy()[0, :2, ..., :3].astype(int), r.outputs.seg.numpy()[0, :2]

  with wp.ScopedDevice("cpu"):
    gpu = rw.upload(b.build())
    alone, _ = images(straight, "taa")
    beside, _ = images([*straight, lens], "taa")
    full, seg = images(straight, "none")
  assert np.abs(alone - beside).max() <= 1
  ids = seg[..., 0] if seg.ndim == 4 else seg
  inside = np.ones_like(ids, bool)
  for dy in range(-2, 3):
    for dx in range(-2, 3):
      inside &= np.roll(ids, (dy, dx), (1, 2)) == ids
  moving = inside & (ids != ids[:, -1:, :1])
  assert moving.sum() > 200
  assert np.abs(alone - full)[moving].max() <= 4


_W, _H = 192, 144


def _pinhole_rays(fovy: float) -> np.ndarray:
  """(_H, _W, 2, 3) the origins and directions of a pinhole camera's pixels."""
  focal = 0.5 * _H / np.tan(np.radians(fovy) / 2.0)
  y, x = np.mgrid[:_H, :_W] + 0.5
  way = np.stack([(x - _W / 2.0) / focal, (_H / 2.0 - y) / focal, -np.ones_like(x)], -1)
  way /= np.linalg.norm(way, axis=-1, keepdims=True)
  return np.stack([np.zeros_like(way), way], 2).astype(np.float32)


_CAMERAS = {
  "pinhole": rw.CameraSpec(fovy=40.0),
  "intrinsics": rw.CameraSpec(intrinsics=(200.0, 200.0, 104.0, 68.0), sensor_size=(_W, _H)),
  "distorted": rw.CameraSpec(fovy=40.0, distortion=(-0.25, 0.08, 0.001, -0.001)),
  "orthographic": rw.CameraSpec(fovy=1.0, projection="orthographic"),
  "fisheye": rw.CameraSpec(fovy=60.0, projection="fisheye"),
  "ftheta": rw.CameraSpec(fovy=60.0, projection="ftheta"),
  "double_sphere": rw.CameraSpec(fovy=60.0, projection="double_sphere", distortion=(0.1, 0.5)),
  "rays": rw.CameraSpec(rays=_pinhole_rays(40.0)),
}


def _box_on_floor() -> rw.GpuScene:
  """A box on a floor under an even sky, on the CPU."""
  b = rw.SceneBuilder()
  floor, box = np.eye(4)[:3].copy(), np.eye(4)[:3].copy()
  floor[2, 3], box[2, 3] = -0.05, 0.15
  b.add_instance("box", size=(3, 3, 0.05), xform=floor, path="floor")
  b.add_instance("box", size=(0.15, 0.15, 0.15), xform=box, path="box")
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.6))
  return rw.upload(b.build(), device="cpu")


def _image(gpu: rw.GpuScene, camera: str, changes: dict[str, object], *, moving: bool = True) -> np.ndarray:
  """The color of `_box_on_floor` from camera `camera` after four frames, at the library's defaults
  with `changes`."""
  s = rw.RenderSettings().replace({"outputs": rw.Outputs.of("rgb", "seg"), **changes})
  pw = rw.PerWorld(pose=["box"]) if moving else None
  turn = np.radians(63.0) / 2.0
  with rw.Renderer(gpu, nworld=1, cameras=[_CAMERAS[camera]], resolution=(_W, _H), settings=s, per_world=pw) as r:
    r.camera_pose.assign(np.array([[[0.0, -1.4, 0.7, np.sin(turn), 0.0, 0.0, np.cos(turn)]]], np.float32))
    for k in range(4):
      r.render(seed=k)
    assert moving or r._display.ambient is None
    assert r.outputs.rgb is not None
    return r.outputs.rgb.numpy()[0, 0, ..., :3].astype(int)


@pytest.mark.library_defaults
@pytest.mark.parametrize("camera", _CAMERAS)
def test_the_default_works_with_every_camera_and_leaves_a_still_scene_alone(camera: str) -> None:
  """Contact shadows are on by default: the floor beside a moving box is darker than with them off;
  with nothing moving, the image is the same to the bit and nothing is kept for them."""
  gpu = _box_on_floor()
  off: dict[str, object] = {"lighting.contact_ao": 0.0}
  np.testing.assert_array_equal(_image(gpu, camera, {}, moving=False), _image(gpu, camera, off, moving=False))
  darker = _image(gpu, camera, off) - _image(gpu, camera, {})
  assert darker.max() > 10 and darker.min() >= -1


@pytest.mark.library_defaults
@pytest.mark.parametrize("aa", ["none", "taa"])
@pytest.mark.parametrize("camera", ["pinhole", "distorted", "orthographic", "fisheye", "rays"])
def test_the_contact_shadow_is_the_same_from_every_depth_output(camera: str, aa: str) -> None:
  """A depth output along the ray, or with another value for the sky, gives the shadow that a planar
  one gives."""
  gpu = _box_on_floor()

  def image(depth: rw.settings.DepthOutput) -> np.ndarray:
    return _image(gpu, camera, {"outputs": rw.Outputs.of("rgb", depth=depth), "aa.mode": aa})

  kind = rw.settings.DepthOutput
  planar = image(kind())
  for depth in (kind(convention="radial"), kind(convention="radial", miss="far"), kind(miss="inf")):
    assert np.abs(image(depth) - planar).max() <= 1, depth
