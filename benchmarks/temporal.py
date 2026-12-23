"""Does the image stay calm? raywarp draws the short films of `sequence.py`, and draws them again as
the truth: the average light of 64 images per frame, their cameras turned by parts of a pixel,
without a temporal filter, then shown through the tone mapper. `python -m benchmarks temporal`
starts this file once per scene.

Where the camera stands still, a number says how far each pixel's change from one frame to the next
is from the true change, in display levels of 255; `--baseline` fails when it grew. A moving camera
has no number. Everything that moves is in one video per scene to look at: raywarp and the truth,
and below them the place that differs most, enlarged."""

from __future__ import annotations

import argparse
import concurrent.futures
import dataclasses
import json
import math
import subprocess
from collections.abc import Iterator
from pathlib import Path

import mujoco_warp as mjw
import numpy as np
import warp as wp

import raywarp as rw
from benchmarks import measure, sequence
from benchmarks import scene as scenes
from benchmarks.renderers import raywarp as ours
from raywarp.core.kernels.abi.output_layout import FlowStatus
from raywarp.core.pipeline.worlds.tables import InstanceColumns
from raywarp.core.post.grading import color
from raywarp.settings.fields import TONE_MAPPERS

SIZE = 512
VARIANTS: dict[str, dict[str, object]] = {"native": {}, "upscaled": {"aa.scale": 2 / 3}}
TRUTH: dict[str, object] = {
  "aa.mode": "none",
  "outputs.hdr": rw.settings.FloatOutput(),
  "outputs.motion": rw.settings.MotionOutput(status=True),
}
SAMPLES = 8  # per side of a pixel, for the truth
MIDDLE = SAMPLES * SAMPLES // 2 + SAMPLES // 2
WARMUP_FRAMES = 40
SPARKLE = 32.0  # a pixel whose change is this far off is seen as a spark
RESTART_FRAMES = 8  # compared with the first frames of a new renderer
CROP = 128  # of the enlarged place


@dataclasses.dataclass(frozen=True)
class Truth:
  """How a film should look: images (n, H, W, 3), the motion to the frame before (n, H, W, 2) in
  pixels, and where that motion can be followed (n, H, W)."""

  images: np.ndarray
  motion: np.ndarray
  known: np.ndarray

  def after(self, frame: int) -> Truth:
    return Truth(self.images[frame:], self.motion[frame:], self.known[frame:])


def inside_pixel(view: scenes.View, samples: int) -> list[scenes.View]:
  """`view` turned to the centers of `samples` x `samples` parts of a pixel."""
  right, up, _ = view.axes().T
  pixel = 2.0 * math.tan(math.radians(view.fovy) / 2.0) * math.dist(view.eye, view.target) / SIZE
  steps = [pixel * ((i + 0.5) / samples - 0.5) for i in range(samples)]
  targets = [np.asarray(view.target) + x * right + y * up for y in steps for x in steps]
  return [dataclasses.replace(view, target=(float(x), float(y), float(z))) for x, y, z in targets]


@wp.kernel
def add_light(hdr: wp.array3d[wp.vec3], light: wp.array2d[wp.vec3]) -> None:
  """Adds the light of every camera's image."""
  camera, y, x = wp.tid()
  wp.atomic_add(light, y, x, hdr[camera, y, x])


@wp.kernel
def show(light: wp.array3d[wp.vec3], scale: float, tone_mapper: int, shown: wp.array3d[wp.uint32]) -> None:
  """`scale` times the light as display levels."""
  world, y, x = wp.tid()
  shown[world, y, x] = color.encode_display(color.display_transform(light[world, y, x] * scale, tone_mapper), 1.0)


class Stage:
  """A renderer whose cameras and objects are placed frame by frame. `views`: one per world. Its
  images are averages over `samples` x `samples` cameras."""

  def __init__(
    self,
    job: measure.Job,
    source: ours.Source,
    changes: dict[str, object],
    views: list[scenes.View],
    samples: int = 1,
  ) -> None:
    self.samples = samples
    self.scene, self.motion = job.scene, job.scene.motion or scenes.Motion()
    self.source, self.views = source, views
    lifted = job.scene.contact.usd if job.scene.contact else ()
    light = () if job.scene.lamp is None else ("active", "pos") if any(job.scene.lamp.move) else ("active",)
    per_world = rw.PerWorld(pose=[*self.motion.usd, *lifted], light=light)
    self.renderer = ours.renderer(job, source, changes, samples**2, per_world)
    self.start = {name: self.renderer.per_world[f"light.{name}"].numpy() for name in light}
    self.bodies = [self.body(patterns) for patterns in (self.motion.usd, lifted)]
    if source.model is not None and source.sim is not None:
      self.model, self.angles = mjw.put_model(source.model), source.sim.qpos.numpy()

  def body(self, patterns: tuple[str, ...]) -> list[tuple[InstanceColumns, np.ndarray]]:
    """The position and rotation tables of the instances matching `patterns`, with their first
    values."""
    if not patterns:
      return []
    tables = [self.renderer.per_world.columns(f"instance.{name}", list(patterns)) for name in ("pos", "rot")]
    return [(table, table.numpy()) for table in tables]

  def place(self, poses: list[sequence.Pose]) -> None:
    """One pose per world."""
    cameras = [[(*v.eye, *v.quaternion()) for v in inside_pixel(pose.view, self.samples)] for pose in poses]
    self.renderer.camera_pose.assign(np.array(cameras, np.float32))
    pose = poses[0]
    for body, motion, share in zip(self.bodies, (self.motion, self.scene.contact), (pose.moved, pose.lifted), strict=True):
      if body and motion is not None:
        change = motion.transform(share)
        (positions, position), (rotations, rotation) = body
        positions.assign((position @ change[:3, :3].T + change[:3, 3]).astype(np.float32))
        rotations.assign((change[:3, :3] @ rotation).astype(np.float32))
    lamp = self.scene.lamp
    if lamp is not None:
      changed = {name: first.copy() for name, first in self.start.items()}
      if not pose.lamp_on:
        changed["active"][:, lamp.light] = 0
      if "pos" in changed:
        changed["pos"][:, lamp.light] += pose.lamp_moved * np.array(lamp.move)
      for name, table in changed.items():
        self.renderer.per_world[f"light.{name}"].assign(table)
    if self.source.model is not None and self.source.sim is not None:
      angles = self.angles.copy()
      for joint, degrees in self.motion.joints.items():
        angles[:, self.source.model.joint(joint).qposadr[0]] += np.radians(degrees * pose.moved)
      self.source.sim.qpos.assign(angles)
      mjw.kinematics(self.model, self.source.sim)

  def draw(self, poses: list[sequence.Pose]) -> None:
    self.place(poses)
    self.renderer.render(self.source.sim)

  def close(self) -> None:
    """Leaves the objects where they started, for the next stage of the same source."""
    self.place([sequence.Pose(view) for view in self.views])
    self.renderer.close()

  def images(self, worlds: list[int]) -> np.ndarray:
    """What each world's camera shows: (worlds, H, W, 3) uint8."""
    rgb = self.renderer.outputs.rgb
    if rgb is None:
      raise RuntimeError("the renderer has no color output")
    return np.stack([rgb[world, 0].numpy()[..., :3] for world in worlds])

  def averages(self) -> np.ndarray:
    """The average light of each world's cameras, shown as the renderer shows it: (worlds, H, W, 3)
    uint8. The renderer averages before its tone mapper too."""
    hdr, settings = self.renderer.outputs.hdr, self.renderer.settings
    if hdr is None or settings.exposure.mode != "manual":
      raise RuntimeError("the truth needs the light of every camera and one exposure for all")
    light = wp.zeros((hdr.shape[0], *hdr.shape[2:]), wp.vec3, hdr.device)
    for world in range(hdr.shape[0]):
      wp.launch(add_light, hdr.shape[1:], inputs=[hdr[world]], outputs=[light[world]], device=hdr.device)
    shown = wp.zeros(light.shape, wp.uint32, hdr.device)
    scale = 2.0**-settings.exposure.ev100 / hdr.shape[1]
    tone_mapper = TONE_MAPPERS[settings.post.tone_mapper]
    wp.launch(show, light.shape, inputs=[light, scale, tone_mapper], outputs=[shown], device=hdr.device)
    return shown.numpy().view(np.uint8).reshape(*shown.shape, 4)[..., :3]


def play(stage: Stage, name: str, worlds: list[int]) -> tuple[np.ndarray, np.ndarray]:
  """Film `name` of `worlds` after the warm-up: (worlds, frames, H, W, 3), and the first frames of
  the warm-up, which follow a restart."""
  films = [sequence.films(stage.scene, view)[name] for view in stage.views]
  stage.renderer.reset_worlds()
  start = []
  for _ in range(WARMUP_FRAMES):
    stage.draw([film[0] for film in films])
    if len(start) < RESTART_FRAMES:
      start.append(stage.images(worlds))
  frames = []
  for i in range(sequence.FRAMES):
    if name == "reset" and i == sequence.RESET:
      stage.renderer.reset_worlds(worlds)
    stage.draw([film[i] for film in films])
    frames.append(stage.images(worlds))
  return np.stack(frames, axis=1), np.stack(start, axis=1)


def own_truth(job: measure.Job, source: ours.Source, views: list[scenes.View], names: list[str]) -> list[dict[str, Truth]]:
  """The films `names` of every view as averages of many images, and the still ones
  made of them."""
  stage = Stage(job, source, TRUTH, views, SAMPLES)
  found: list[dict[str, Truth]] = [{} for _ in views]
  for name in names:
    films = [sequence.films(job.scene, view)[name] for view in views]
    stage.renderer.reset_worlds()
    stage.draw([film[0] for film in films])  # a first frame has no motion yet
    images, motion, known = [], [], []
    for i in range(sequence.FRAMES):
      stage.draw([film[i] for film in films])
      made = stage.renderer.outputs
      if made.motion is None or made.flow_status is None:
        raise RuntimeError("the renderer has no motion output")
      images.append(stage.averages())
      worlds = range(len(views))  # the motion of the camera nearest to the pixel's center
      motion.append(np.stack([made.motion[world, MIDDLE].numpy() for world in worlds]))
      status = np.stack([made.flow_status[world, MIDDLE].numpy() for world in worlds])
      known.append(np.isin(status, (FlowStatus.VALID, FlowStatus.MISS)))
    for world, truth in enumerate(found):
      truth[name] = Truth(*(np.stack([frame[world] for frame in kind]) for kind in (images, motion, known)))
  stage.close()
  for truth in found:
    first = truth["pan"].images[:1]
    truth["still"] = unmoving(first, first)
    if "moving" in truth:
      truth["reset"] = unmoving(truth["moving"].images[-1:], first)
  return found


def unmoving(before: np.ndarray, after: np.ndarray) -> Truth:
  """A film of two images (1, H, W, 3): one until the restart, one from there."""
  images = np.concatenate([np.repeat(before, sequence.RESET, 0), np.repeat(after, sequence.FRAMES - sequence.RESET, 0)])
  return Truth(images, np.zeros((*images.shape[:3], 2), np.float32), np.ones(images.shape[:3], bool))


def followed(image: np.ndarray, motion: np.ndarray) -> np.ndarray:
  """`image` (H, W, 3) of the frame before, read where each pixel's surface was (bilinear)."""
  if not motion.any():
    return image.astype(np.float32)
  height, width, _ = image.shape
  y, x = np.mgrid[:height, :width].astype(np.float32)
  x = np.clip(x + motion[..., 0], 0, width - 1.001)
  y = np.clip(y + motion[..., 1], 0, height - 1.001)
  left, top = x.astype(int), y.astype(int)
  right, down = (x - left)[..., None], (y - top)[..., None]
  image = image.astype(np.float32)
  above = image[top, left] * (1 - right) + image[top, left + 1] * right
  below = image[top + 1, left] * (1 - right) + image[top + 1, left + 1] * right
  return above * (1 - down) + below * down


def change_errors(frames: np.ndarray, truth: Truth) -> np.ndarray:
  """(n - 1, H, W): how far each frame's change is from the true one; NaN where it is unknown."""

  def error(i: int) -> np.ndarray:
    ours_, true = (film[i] - followed(film[i - 1], truth.motion[i]) for film in (frames, truth.images))
    return np.where(truth.known[i], np.abs(ours_ - true).mean(-1), np.nan).astype(np.float32)

  with concurrent.futures.ThreadPoolExecutor(8) as pool:
    return np.stack(list(pool.map(error, range(1, len(frames)))))


def spread(errors: np.ndarray) -> dict[str, float]:
  """The mean, the 99.9th percentile, and how many pixels per frame spark."""
  known = errors[~np.isnan(errors)]
  sparks = float((known > SPARKLE).sum() / len(errors))
  return {"mean": round(float(known.mean()), 3), "p999": round(float(np.quantile(known, 0.999)), 2), "sparks": round(sparks, 1)}


def write_film(path: Path, frames: np.ndarray) -> None:
  """(n, H, W, 3) uint8 as an MP4."""
  _, height, width, _ = frames.shape
  source = ["-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{width}x{height}", "-r", str(sequence.FPS), "-i", "-"]
  target = ["-c:v", "libx264", "-crf", "12", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)]
  path.parent.mkdir(parents=True, exist_ok=True)
  subprocess.run(["ffmpeg", "-y", "-loglevel", "error", *source, *target], input=frames.tobytes(), check=True)


def worst_window(frames: np.ndarray, truth: np.ndarray) -> tuple[int, int]:
  """(top, left) of the window that differs most in its worst frame."""
  height, width = (size // CROP for size in frames.shape[1:3])
  gap = np.stack([np.abs(a.astype(np.float32) - b).mean(-1) for a, b in zip(frames, truth, strict=True)])
  tiles = gap[:, : height * CROP, : width * CROP].reshape(-1, height, CROP, width, CROP).mean((2, 4)).max(0)
  row, column = divmod(int(tiles.argmax()), width)
  return row * CROP, column * CROP


def beside(frames: np.ndarray, truth: np.ndarray) -> np.ndarray:
  """raywarp left, the truth right; below, the worst window of each, enlarged to the same width."""
  top, left = worst_window(frames, truth)
  zoom = frames.shape[2] // CROP
  places = [film[:, top : top + CROP, left : left + CROP].repeat(zoom, 1).repeat(zoom, 2) for film in (frames, truth)]
  return np.concatenate([np.concatenate([frames, truth], 2), np.concatenate(places, 2)], 1)


def rows(scene: scenes.Scene, worlds: int, variants: list[str], folder: Path) -> Iterator[dict[str, object]]:
  """One row per variant, film with a still camera and watched world (the first and the last);
  writes one video of all films per variant and watched world."""
  job = measure.Job(scene, "balanced", worlds, SIZE, SIZE, folder)
  source, views = ours.upload(job), job.views
  watched = sorted({0, worlds - 1})
  few = dataclasses.replace(job, worlds=len(watched))
  same = source.sim is None or few.worlds == worlds
  names = [name for name in sequence.films(scene, scene.view) if name not in ("still", "reset")]
  own = own_truth(few, source if same else ours.upload(few), [views[world] for world in watched], names)
  for variant in variants:
    stage = Stage(job, source, VARIANTS[variant], views)
    begin: list[np.ndarray] = []  # each world's first frames after a restart, at the first pose
    video: list[list[np.ndarray]] = [[] for _ in watched]
    for name in own[0]:
      films, start = play(stage, name, watched)
      begin = begin or list(start)
      first = sequence.RESET if name == "reset" else 0
      for i, world in enumerate(watched):
        frames, truth = films[i][first:], own[i][name].after(first)
        if name != "still":
          video[i].append(beside(frames, truth.images))
        if name in sequence.CAMERA_MOVES:
          continue
        row: dict[str, object] = {"variant": variant, "film": name, "worlds": worlds, "world": world}
        row |= spread(change_errors(frames, truth))
        if name == "reset":
          left = np.abs(frames[:RESTART_FRAMES].astype(np.float32) - begin[i]).mean((1, 2, 3)).max()
          row["old_episode"] = round(float(left), 3)
        yield row
    stage.close()
    for world, parts in zip(watched, video, strict=True):
      write_film(folder / f"{scene.name}-{variant}-{worlds}w-world{world}.mp4", np.concatenate(parts))


COLUMNS = ("mean", "p999", "sparks", "old_episode")


def print_table(found: list[dict]) -> None:
  print("| Film | Mean | 99.9th | Sparks per frame | Old episode |\n|---|---|---|---|---|")
  for row in found:
    print(f"| {label(row)} | {' | '.join(str(row.get(column, '-')) for column in COLUMNS)} |")


def label(row: dict) -> str:
  return f"{row['scene']} {row['film']} {row['variant']}, world {row['world']} of {row['worlds']}"


def worse(found: list[dict], before: list[dict], limit: float = 1.05, slack: float = 0.05) -> list[str]:
  """The measurements more than `limit` times plus `slack` above those of `before`."""
  old = {label(row): row for row in before}
  return [
    f"{label(row)}, {column}: {old[label(row)][column]} -> {row[column]}"
    for row in found
    for column in COLUMNS
    if column in row and label(row) in old and row[column] > limit * old[label(row)][column] + slack
  ]


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--scene", required=True)
  p.add_argument("--worlds", type=int, required=True)
  p.add_argument("--variant", nargs="+", choices=list(VARIANTS), required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--commit", required=True)
  p.add_argument("--baseline", required=True, help="a commit measured before, or empty")
  a = p.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  file = a.out / "temporal.jsonl"
  found = []
  for row in rows(scenes.load(a.scene), a.worlds, a.variant, a.out / "temporal" / a.commit):
    found.append({"scene": a.scene, "commit": a.commit} | row)
    with file.open("a") as lines:
      lines.write(json.dumps(found[-1]) + "\n")
  print_table(found)
  if a.baseline:
    data = [json.loads(line) for line in file.read_text().splitlines()]
    slower = worse(found, [row for row in data if row["commit"] == a.baseline])
    print(f"\nLess calm than {a.baseline}: {len(slower)}")
    print("\n".join(slower))
    raise SystemExit(bool(slower))


if __name__ == "__main__":
  main()
