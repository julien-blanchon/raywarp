"""What `aa.mode="taa"` shows, at `aa.scale` 1 and below: a still view converges, thin things
included, and nothing trails, nor does what a mirror or glass shows."""

from __future__ import annotations

import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw

SIZE = 48
SCALES = pytest.mark.parametrize("scale", [1.0, 2 / 3])


def _scene(light: tuple[float, float, float] = (0.5, 0.5, 0.5)) -> rw.GpuScene[None]:
  """A white wire, half a pixel wide, and a white ball in front of a dark wall, lit by the sky."""
  b = rw.SceneBuilder()
  dark, white = (b.add_material(rw.Material(base_color=(c, c, c), specular_roughness=0.9)) for c in (0.1, 0.9))
  b.add_instance("box", size=(9.0, 0.1, 9.0), xform=np.c_[np.eye(3), [0.0, 2.0, 0.0]], material=dark, path="wall")
  tilt = np.array([[np.cos(0.1), 0.0, np.sin(0.1)], [0.0, 1.0, 0.0], [-np.sin(0.1), 0.0, np.cos(0.1)]])
  b.add_instance("box", size=(3.0, 0.011, 0.011), xform=np.c_[tilt, [0.0, 0.0, 0.6]], material=white, path="wire")
  b.add_instance("sphere", size=(0.3, 0.0, 0.0), xform=np.c_[np.eye(3), [0.0, 0.0, -0.3]], material=white, path="ball")
  sky = np.full((8, 16, 3), light, np.float32)
  return rw.upload(b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))


def _mirror_and_glass() -> rw.GpuScene[None]:
  """A mirror (left half) that shows a white ball behind the camera, and a block of glass (right
  half) with a white ball behind it, in front of a dark wall."""
  b = rw.SceneBuilder()
  dark, white = (b.add_material(rw.Material(base_color=(c, c, c), specular_roughness=0.9)) for c in (0.1, 0.9))
  mirror = b.add_material(rw.Material(base_color=(0.95,) * 3, base_metalness=1.0, specular_roughness=0.02))
  glass = b.add_material(rw.Material(base_color=(1.0,) * 3, transmission_weight=1.0, specular_roughness=0.02))
  for path, shape, size, at, material in (
    ("wall", "box", (9.0, 0.1, 9.0), (0.0, 3.0, 0.0), dark),
    ("back", "box", (9.0, 0.1, 9.0), (0.0, -6.0, 0.0), dark),
    ("mirror", "box", (1.0, 0.05, 2.0), (-1.05, 1.0, 0.0), mirror),
    ("glass", "box", (0.6, 0.1, 1.2), (0.65, -0.3, 0.0), glass),
    ("ball", "sphere", (0.3, 0.0, 0.0), (-1.0, -3.5, 0.0), white),
    ("ball2", "sphere", (0.25, 0.0, 0.0), (0.5, 1.5, 0.0), white),
  ):
    b.add_instance(shape, size=size, xform=np.c_[np.eye(3), at], material=material, path=path)
  sky = np.full((8, 16, 3), 0.5, np.float32)
  return rw.upload(b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))


def _renderer(
  scene: rw.GpuScene[None],
  *,
  taa: bool,
  scale: float = 1.0,
  moving: str = "ball",
  shadows: bool = False,
  light: tuple[str, ...] = (),
  nworld: int = 1,
  brighter: float = 0.0,
  outputs: rw.Outputs | None = None,
) -> rw.Renderer[None]:
  """One view of the scene per world: TAA of images traced at `scale`, or 8x8 samples per pixel."""
  settings = rw.RenderSettings().replace(
    **{
      "aa.mode": "taa" if taa else "none",
      "aa.spp": 1 if taa else 8,
      "aa.scale": scale,
      "gi.enabled": False,
      "shadows.enabled": shadows,
      "exposure.mode": "auto",
      "exposure.adaptation": "locked",
      "exposure.compensation": brighter,
      "performance.traversal": "software",
      "outputs": outputs or rw.Outputs.of("rgb"),
    }
  )
  r = rw.Renderer(
    scene,
    nworld=nworld,
    cameras=[rw.CameraSpec(fovy=45.0)],
    resolution=(SIZE, SIZE),
    settings=settings,
    per_world=rw.PerWorld(pose=[moving], light=light),
  )
  half = np.sqrt(0.5)
  r.camera_pose.assign(np.tile(np.array([0.0, -2.5, 0.0, half, 0.0, 0.0, half], np.float32), (nworld, 1, 1)))
  return r


def _frame(r: rw.Renderer[None]) -> np.ndarray:
  """The next frame in display levels."""
  r.render()
  return required(r.outputs.rgb).numpy()[0, 0, ..., :3].astype(np.float32)


@SCALES
def test_a_still_view_converges_to_many_samples_per_pixel(scale: float) -> None:
  with wp.ScopedDevice("cpu"):
    scene = _scene()
    with _renderer(scene, taa=False) as r:
      truth = _frame(r)
    with _renderer(scene, taa=True, scale=scale) as r:
      for _ in range(64):
        r.render()
      frames = np.stack([_frame(r) for _ in range(16)])
  wire = np.s_[: SIZE // 3]
  swing, error = np.ptp(frames, axis=0)[wire], np.abs(frames.mean(axis=0) - truth)[wire]
  assert (swing > 16).mean() < 0.05
  assert error.mean() < 3


def test_a_still_wall_of_ribs_finer_than_a_pixel_stays_calm() -> None:
  """Neighbouring pixels see the same part of their ribs in a frame, so in some frames the 3x3
  pixels are all light or all dark: only the pixel's own past says that it is a mix."""
  b = rw.SceneBuilder()
  dark, light = (b.add_material(rw.Material(base_color=(c, c, c), specular_roughness=0.9)) for c in (0.1, 0.8))
  b.add_instance("box", size=(9.0, 0.1, 9.0), xform=np.c_[np.eye(3), [0.0, 0.2, 0.0]], material=light, path="ball")
  pixel = 2 * 2.5 * np.tan(np.radians(22.5)) / SIZE
  for i in range(-30, 30):
    rib = np.c_[np.eye(3), [1.1 * pixel * i, 0.0, 0.0]]
    b.add_instance("box", size=(0.165 * pixel, 0.02, 3.0), xform=rib, material=dark, path=f"rib{i}")
  sky = np.full((8, 16, 3), 0.5, np.float32)
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))
    with _renderer(scene, taa=True) as r:
      frames = np.stack([_frame(r) for _ in range(64)])[48:]
  sparks = np.abs(np.diff(frames, axis=0)).mean(-1) > 32
  assert sparks.mean() < 0.06


@SCALES
def test_a_speck_finer_than_a_pixel_never_fills_its_pixel(scale: float) -> None:
  """One sample in many hits it. Such a sample must not be all a new average shows, nor end the
  average of a pixel that was calm."""
  b = rw.SceneBuilder()
  dark, light = (b.add_material(rw.Material(base_color=(c, c, c), specular_roughness=0.9)) for c in (0.02, 0.8))
  b.add_instance("box", size=(9.0, 0.1, 9.0), xform=np.c_[np.eye(3), [0.0, 0.2, 0.0]], material=light, path="ball")
  pixel = 2 * 2.5 * np.tan(np.radians(22.5)) / SIZE
  for i in range(49):
    speck = np.c_[np.eye(3), [6.3 * pixel * (i % 7 - 3), 0.0, 6.3 * pixel * (i // 7 - 3)]]
    b.add_instance("box", size=(0.15 * pixel, 0.02, 0.15 * pixel), xform=speck, material=dark, path=f"speck{i}")
  sky = np.full((8, 16, 3), 0.5, np.float32)
  with wp.ScopedDevice("cpu"):
    scene = rw.upload(b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))
    with _renderer(scene, taa=True, scale=scale) as r:
      frames = np.stack([_frame(r) for _ in range(48)]).mean(-1)
  assert frames.min() > 0.5 * np.median(frames)


@SCALES
def test_red_light_stays_red(scale: float) -> None:
  """A new average moves a sample unlike all around it toward them: that must not make a color which
  neither has."""
  with wp.ScopedDevice("cpu"):
    scene = _scene(light=(0.5, 0.0, 0.0))
    with _renderer(scene, taa=True, scale=scale, outputs=rw.Outputs.of("hdr")) as r:
      for _ in range(3):
        r.render()
        red, green, blue = np.moveaxis(required(r.outputs.hdr).numpy()[0, 0], -1, 0)
        assert red.max() > 0.1
        assert max(green.max(), blue.max()) < 1e-6


def test_bright_dots_stay_when_a_shadow_falls_on_them() -> None:
  """The new light starts new averages. A dot of one pixel is then unlike all around it, but its
  past says that it belongs there."""
  b = rw.SceneBuilder()
  dark, light = (b.add_material(rw.Material(base_color=(c, c, c), specular_roughness=0.9)) for c in (0.02, 0.8))
  b.add_instance("box", size=(9.0, 0.1, 9.0), xform=np.c_[np.eye(3), [0.0, 0.1, 0.0]], material=dark, path="floor")
  b.add_instance("sphere", size=(0.35, 0.0, 0.0), xform=np.c_[np.eye(3), np.zeros(3)], material=dark, path="ball")
  pixel = 2 * 2.5 * np.tan(np.radians(22.5)) / SIZE
  for x, z in ((-3.5, -3.5), (-3.5, 3.5), (3.5, -3.5), (3.5, 3.5)):
    dot = np.c_[np.eye(3), [x * pixel, 0.0, z * pixel]]
    b.add_instance("box", size=(0.6 * pixel, 0.002, 0.6 * pixel), xform=dot, material=light, path=f"dot{x}{z}")
  sun = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])  # along +y, as the view
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=3.0, angle=0.1, xform=sun))
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.3))
  dots = np.ix_([20, 27], [20, 27])
  with wp.ScopedDevice("cpu"), _renderer(rw.upload(b.build()), taa=True, shadows=True) as r:
    ball = r.per_world.columns("instance.pos", "ball")
    ball.assign(np.array([[[3.0, -4.0, 0.0]]], np.float32))
    before = [_frame(r)[dots] for _ in range(48)][-1]
    ball.assign(np.array([[[0.0, -4.0, 0.0]]], np.float32))
    after = np.stack([_frame(r)[dots] for _ in range(48)])
  assert after[-1].max() < 0.9 * before.min()
  assert after.min() > 0.9 * after[-1].min()


def test_edges_do_not_flash_while_the_camera_creeps() -> None:
  """At a small part of a pixel per frame the first sample beyond an edge comes after many on this
  side. It looks like new light, and must not fill its pixel for a frame."""
  b = rw.SceneBuilder()
  dark, light = (b.add_material(rw.Material(base_color=(c, c, c), specular_roughness=0.9)) for c in (0.03, 0.8))
  b.add_instance("box", size=(9.0, 0.1, 9.0), xform=np.c_[np.eye(3), [0.0, 0.2, 0.0]], material=light, path="ball")
  tilt = np.array([[np.cos(0.1), 0.0, np.sin(0.1)], [0.0, 1.0, 0.0], [-np.sin(0.1), 0.0, np.cos(0.1)]])
  for i in range(-3, 4):
    b.add_instance("box", size=(3.0, 0.01, 0.06), xform=np.c_[tilt, [0.0, 0.09, 0.3 * i]], material=dark, path=f"bar{i}")
  sky = np.full((8, 16, 3), 0.5, np.float32)
  pixel = 2 * 2.6 * np.tan(np.radians(22.5)) / SIZE

  def step(r: rw.Renderer[None], i: int) -> np.ndarray:
    """The frame of a camera that went `i` times 0.05 pixels up."""
    pose = np.array([[[0.0, -2.5, 0.05 * pixel * i, np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]]], np.float32)
    r.camera_pose.assign(pose)
    return _frame(r).mean(-1)

  with wp.ScopedDevice("cpu"):
    scene = rw.upload(b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))
    with _renderer(scene, taa=True) as r:
      for _ in range(40):
        step(r, 0)
      frames = np.stack([step(r, i) for i in range(32)])
  before, now, after = frames[:-2], frames[1:-1], frames[2:]
  flash = (np.minimum(before, after) - now > 60) | (now - np.maximum(before, after) > 60)
  assert flash.mean() < 0.0005, f"{flash.sum((1, 2))}"


def test_the_image_keeps_up_with_a_creeping_camera() -> None:
  """At a small part of a pixel per frame a long average falls behind and blurs: details of a pixel
  or two are no farther from the truth than in motion."""
  b = rw.SceneBuilder()
  grey = np.random.default_rng(0).integers(20, 235, (96, 96, 1), dtype=np.uint8).repeat(4, 0).repeat(4, 1).repeat(4, 2)
  grey[..., 3] = 255
  noise = rw.Material(textures=((rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(b.add_texture(grey))),))
  wall = np.c_[np.eye(3), [0.0, 0.2, 0.0]]
  b.add_instance("box", size=(2.0, 0.1, 2.0), xform=wall, material=b.add_material(noise), path="ball")
  sky = np.full((8, 16, 3), 0.5, np.float32)
  pixel = 2 * 2.6 * np.tan(np.radians(22.5)) / SIZE

  def step(r: rw.Renderer[None], way: float) -> np.ndarray:
    """The frame of a camera that went `way` pixels to the upper right."""
    x, z = 0.6 * way * pixel, 0.8 * way * pixel
    r.camera_pose.assign(np.array([[[x, -2.5, z, np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]]], np.float32))
    return _frame(r)

  with wp.ScopedDevice("cpu"):
    scene = rw.upload(b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))
    with _renderer(scene, taa=False) as r:
      truth = step(r, 2.4)
    error = []
    for speed in (0.08, 0.12):
      with _renderer(scene, taa=True) as r:
        for i in range(56):
          shown = step(r, 2.4 + speed * (i - 55))
      error.append(np.abs(shown - truth).mean())
  assert error[0] < 1.1 * error[1]


def test_the_edges_of_dark_bars_before_a_bright_window_stay_straight_while_the_camera_moves() -> None:
  """The window is many times brighter than white: in an average of few samples one sample of it
  outweighs the others, and single pixels stick out of the edges."""
  b = rw.SceneBuilder()
  dark, light = (b.add_material(rw.Material(base_color=(c, c, c), specular_roughness=0.9)) for c in (0.01, 0.9))
  b.add_instance("box", size=(9.0, 0.1, 9.0), xform=np.c_[np.eye(3), [0.0, 2.0, 0.0]], material=light, path="ball")
  tilt = np.array([[np.cos(0.1), 0.0, np.sin(0.1)], [0.0, 1.0, 0.0], [-np.sin(0.1), 0.0, np.cos(0.1)]])
  for i in range(-3, 4):
    b.add_instance("box", size=(0.08, 0.02, 3.0), xform=np.c_[tilt, [0.4 * i, 0.0, 0.0]], material=dark, path=f"bar{i}")
  sky = np.full((8, 16, 3), 0.5, np.float32)
  pixel = 2 * 2.5 * np.tan(np.radians(22.5)) / SIZE

  def step(r: rw.Renderer[None], i: int) -> np.ndarray:
    """The frame of a camera that went `i` times 0.4 pixels to the right."""
    pose = np.array([[[0.4 * pixel * i, -2.5, 0.0, np.sqrt(0.5), 0.0, 0.0, np.sqrt(0.5)]]], np.float32)
    r.camera_pose.assign(pose)
    return _frame(r)

  with wp.ScopedDevice("cpu"):
    scene = rw.upload(b.build().with_lighting(rw.Lighting(envmap=sky, envmap_intensity=1.0)))
    with _renderer(scene, taa=False, brighter=4.0) as r:
      truth = np.stack([step(r, i) for i in range(16, 28)])
    with _renderer(scene, taa=True, brighter=4.0) as r:
      error = (np.stack([step(r, i) for i in range(28)])[16:] - truth).mean(-1)
  inner = np.s_[:, 1:-1, 1:-1]
  around = sum(np.roll(error, (y, x), (1, 2)) for y in (-1, 0, 1) for x in (-1, 0, 1)) / 9
  assert (np.abs(error - around)[inner] > 48).mean() < 0.04


@SCALES
def test_an_object_that_leaves_shows_no_trail(scale: float) -> None:
  xs = np.r_[np.zeros(32), np.linspace(0.1, 0.8, 8)]  # at rest, then away

  def last(scene: rw.GpuScene[None], path: np.ndarray, *, taa: bool, scale: float = 1.0) -> np.ndarray:
    """The frame after the ball went along `path`."""
    with _renderer(scene, taa=taa, scale=scale) as r:
      ball = r.per_world.columns("instance.pos", "ball")
      for x in path[:-1]:
        ball.assign(np.array([[[x, 0.0, -0.3]]], np.float32))
        r.render()
      ball.assign(np.array([[[path[-1], 0.0, -0.3]]], np.float32))
      return _frame(r)

  with wp.ScopedDevice("cpu"):
    scene = _scene()
    error = np.abs(last(scene, xs, taa=True, scale=scale) - last(scene, xs[-1:], taa=False))
  assert error[SIZE // 2 :, : SIZE // 2 + 4].max() <= 8  # where the ball came from


def _shadow_on_floor() -> rw.GpuScene[None]:
  """A gray floor lit by the sky and a lamp; a ball behind the camera throws its shadow on it."""
  b = rw.SceneBuilder()
  gray = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.9))
  b.add_instance("box", size=(9.0, 0.1, 9.0), xform=np.c_[np.eye(3), [0.0, 0.1, 0.0]], material=gray, path="floor")
  b.add_instance("sphere", size=(0.35, 0.0, 0.0), xform=np.c_[np.eye(3), np.zeros(3)], material=gray, path="ball")
  sun = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])  # along +y, as the view
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=3.0, angle=0.1, xform=sun))
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.3))
  return rw.upload(b.build())


@SCALES
def test_a_switched_off_lamp_leaves_nothing_behind(scale: float) -> None:
  """Without the lamp the floor has one brightness in every world, from the first dark frame on."""
  worlds = 3
  with (
    wp.ScopedDevice("cpu"),
    _renderer(_shadow_on_floor(), taa=True, scale=scale, shadows=True, light=("active",), nworld=worlds) as r,
  ):
    r.per_world.columns("instance.pos", "ball").assign(np.tile(np.array([0.0, -4.0, 0.0], np.float32), (worlds, 1, 1)))
    for _ in range(40):
      r.render()
    lit = required(r.outputs.rgb).numpy()[:, 0, ..., :3].astype(int)
    r.per_world["light.active"].assign(np.zeros((worlds, 1), bool))
    r.render()
    dark = required(r.outputs.rgb).numpy()[:, 0, ..., :3].astype(int)
  assert np.ptp(lit, axis=(1, 2, 3)).min() > 60
  assert np.ptp(dark, axis=(1, 2, 3)).max() <= 1


@SCALES
def test_a_moving_shadow_leaves_no_trail(scale: float) -> None:
  """The floor never moves, so only its brightness tells TAA that the shadow passed."""
  step = 3 * 2.5 * 2 * np.tan(np.radians(22.5)) / SIZE  # three pixels
  xs = np.r_[np.full(32, -0.6), np.linspace(step, 8 * step, 8) - 0.6]

  def last(scene: rw.GpuScene[None], path: np.ndarray, *, taa: bool, scale: float = 1.0) -> np.ndarray:
    """The last frame of the shadow's way along `path`; the ball itself is behind the camera."""
    with _renderer(scene, taa=taa, scale=scale, shadows=True) as r:
      ball = r.per_world.columns("instance.pos", "ball")
      for x in path[:-1]:
        ball.assign(np.array([[[x, -4.0, 0.0]]], np.float32))
        r.render()
      ball.assign(np.array([[[path[-1], -4.0, 0.0]]], np.float32))
      return _frame(r)

  with wp.ScopedDevice("cpu"):
    scene = _shadow_on_floor()
    truth = last(scene, xs[-1:], taa=False)
    error = np.abs(last(scene, xs, taa=True, scale=scale) - truth)
  assert np.ptp(truth) > 60
  inside = np.s_[SIZE // 2 - 4 : SIZE // 2 + 4, 20:]  # away from the edge of the shadow at rest
  around = np.stack([np.roll(truth, (dy, dx), axis=(0, 1)) for dy in range(-1, 2) for dx in range(-1, 2)])
  flat = np.ptp(around, axis=0) < 1  # the edge itself has one sample per pixel
  assert error[inside][flat[inside]].mean() < 1
  # A smaller traced image: a few pixels at the new edge still wait for a sample of their own.
  assert scale < 1.0 or error[inside][flat[inside]].max() <= 2


def test_a_moving_shadow_leaves_no_copies_of_its_edge_under_a_moving_camera() -> None:
  """The passing edge raises a pixel's deviation over time, which must not keep the old light."""
  b = rw.SceneBuilder()
  gray = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5), specular_roughness=0.9))
  b.add_instance("box", size=(9.0, 0.1, 9.0), xform=np.c_[np.eye(3), [0.0, 0.1, 0.0]], material=gray, path="floor")
  b.add_instance("box", size=(0.35, 0.01, 0.35), xform=np.c_[np.eye(3), np.zeros(3)], material=gray, path="ball")
  sun = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 0.0, -1.0, 0.0], [0.0, 1.0, 0.0, 0.0]])  # along +y, as the view
  b.add_light(rw.Light(kind=rw.scene.LightKind.DISTANT, intensity=3.0, angle=0.1, xform=sun))
  b.add_environment(rw.scene.EnvironmentLight(intensity=0.3))
  pixel = 2.5 * 2 * np.tan(np.radians(22.5)) / SIZE
  half = np.sqrt(0.5)

  def frames(scene: rw.GpuScene[None], steps: range, *, taa: bool) -> np.ndarray:
    """The camera goes half a pixel down a frame, the shadow as much to the right."""
    images = []
    with _renderer(scene, taa=taa, shadows=True) as r:
      ball = r.per_world.columns("instance.pos", "ball")
      for i in steps:
        z = -0.5 * pixel * i
        r.camera_pose.assign(np.array([[[0.0, -2.5, z, half, 0.0, 0.0, half]]], np.float32))
        ball.assign(np.array([[[0.5 * pixel * (i - 13), -4.0, z]]], np.float32))
        images.append(_frame(r).mean(-1))
    return np.stack(images)

  with wp.ScopedDevice("cpu"):
    scene = rw.upload(b.build())
    truth = frames(scene, range(14, 26), taa=False)
    error = np.abs(frames(scene, range(26), taa=True)[14:] - truth)
  around = np.stack([np.roll(truth, (y, x), (1, 2)) for y in range(-1, 2) for x in range(-1, 2)])
  flat = np.ptp(around, axis=0) < 1  # the edge itself has few samples per pixel
  assert error[:, 2:-2, 2:-2][flat[:, 2:-2, 2:-2]].max() <= 8


@SCALES
@pytest.mark.parametrize(("ball", "home"), [("ball", (-1.0, -3.5, 0.0)), ("ball2", (0.5, 1.5, 0.0))])
def test_a_mirror_and_glass_forget_an_object_that_moved(ball: str, home: tuple[float, float, float], scale: float) -> None:
  """The mirror and the glass never move, so only the marks of what they show tell TAA."""
  xs = np.r_[np.zeros(32), np.linspace(0.05, 0.6, 12), np.full(6, 0.6)]  # at rest, moves, rests

  def last(scene: rw.GpuScene[None], path: np.ndarray, *, taa: bool, scale: float = 1.0) -> np.ndarray:
    """The last frame of the ball's way along `path`."""
    with _renderer(scene, taa=taa, scale=scale, moving=ball) as r:
      pos = r.per_world.columns("instance.pos", ball)
      for x in path:
        pos.assign(np.array([[[home[0] + x, home[1], 0.3 * x]]], np.float32))
        r.render()
      return required(r.outputs.rgb).numpy()[0, 0, ..., :3].astype(np.float32)

  with wp.ScopedDevice("cpu"):
    scene = _mirror_and_glass()
    error = np.abs(last(scene, xs, taa=True, scale=scale) - last(scene, xs[-1:], taa=False))
  half = np.s_[:, 1 : SIZE // 2 - 1] if ball == "ball" else np.s_[:, SIZE // 2 + 1 : -1]
  assert error[half].mean() < (1 if scale == 1 else 2)


@SCALES
def test_worlds_and_cameras_do_not_mix(scale: float) -> None:
  """Beside another camera, and beside a world that is reset, each image is what it is alone."""
  half = np.sqrt(0.5)
  poses = np.array([[0.0, -2.5, 0.0, half, 0.0, 0.0, half], [0.4, -2.0, 0.1, half, 0.0, 0.0, half]], np.float32)

  def make(nworld: int, cameras: np.ndarray) -> rw.Renderer[None]:
    with _renderer(scene, taa=True, scale=scale) as one:
      settings = one.settings
    r = rw.Renderer(
      scene,
      nworld=nworld,
      cameras=[rw.CameraSpec(fovy=45.0)] * len(cameras),
      resolution=(SIZE, 32),
      settings=settings,
      per_world=rw.PerWorld(pose=["ball"]),
    )
    r.camera_pose.assign(np.tile(cameras, (nworld, 1, 1)))
    return r

  def frame(r: rw.Renderer[None], world: int, camera: int, x: list[float]) -> np.ndarray:
    """The next frame with each world's ball at `x`."""
    ball = np.array([[[a, 0.0, -0.3]] for a in x], np.float32)
    r.per_world.columns("instance.pos", "ball").assign(ball)
    r.render()
    return required(r.outputs.rgb).numpy()[world, camera].astype(np.int32)

  with wp.ScopedDevice("cpu"):
    scene = _scene()
    with make(2, poses) as both, make(1, poses[1:]) as alone, make(1, poses[:1]) as fresh:
      for i in range(12):
        shown, expected = frame(both, 1, 1, [0.05 * i, 0.0]), frame(alone, 0, 0, [0.0])
        np.testing.assert_allclose(shown, expected, atol=1)
      both.reset_worlds([0])
      after = frame(both, 0, 0, [0.0, 0.0])
      np.testing.assert_allclose(after, frame(fresh, 0, 0, [0.0]), atol=1)
      np.testing.assert_allclose(frame(both, 1, 1, [0.0, 0.0]), [frame(alone, 0, 0, [0.0]) for _ in range(2)][1], atol=1)
