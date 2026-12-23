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


def _scene() -> rw.GpuScene[None]:
  """A white wire, half a pixel wide, and a white ball in front of a dark wall."""
  b = rw.SceneBuilder()
  dark, white = (b.add_material(rw.Material(base_color=(c, c, c), specular_roughness=0.9)) for c in (0.1, 0.9))
  b.add_instance("box", size=(9.0, 0.1, 9.0), xform=np.c_[np.eye(3), [0.0, 2.0, 0.0]], material=dark, path="wall")
  tilt = np.array([[np.cos(0.1), 0.0, np.sin(0.1)], [0.0, 1.0, 0.0], [-np.sin(0.1), 0.0, np.cos(0.1)]])
  b.add_instance("box", size=(3.0, 0.011, 0.011), xform=np.c_[tilt, [0.0, 0.0, 0.6]], material=white, path="wire")
  b.add_instance("sphere", size=(0.3, 0.0, 0.0), xform=np.c_[np.eye(3), [0.0, 0.0, -0.3]], material=white, path="ball")
  sky = np.full((8, 16, 3), 0.5, np.float32)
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
      "performance.traversal": "software",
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
