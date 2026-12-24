"""What each feature of raywarp's balanced preset costs in a scene: the preset with one feature
turned off at a time (`feature_costs.SWITCHES`, those of `Renderer.profile(features=True)`), its
frame time and how much its image differs. `python -m benchmarks costs` starts this file once per
number of worlds and part; `report` prints the table."""

from __future__ import annotations

import argparse
import json
import statistics
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from benchmarks import measure
from benchmarks import scene as scenes
from benchmarks.renderers import raywarp as ours
from raywarp.core.pipeline.feature_costs import SWITCHES

BASE = "balanced"
VISIBLE = 8  # a pixel changed visibly when a channel differs by more than this, of 255
VIEWS = 8  # worlds compared
WARMUP_FRAMES = 4  # enough for the timing: every frame costs the same once compiled


def times(loaded: measure.Loaded) -> dict[str, object]:
  intervals = measure.frame_times(loaded, WARMUP_FRAMES)
  return {"ms": round(statistics.median(intervals), 4), "intervals_ms": [round(v, 4) for v in intervals]}


def image_change(images: np.ndarray, base: np.ndarray) -> dict[str, object]:
  """How much (views, height, width, 3) uint8 `images` differ from `base`."""
  difference = np.abs(images.astype(np.int16) - base)
  changed = (difference.max(axis=-1) > VISIBLE).mean(axis=(1, 2))
  return {"mean_difference": float(difference.mean()), "changed": float(changed.mean()), "worst_view": float(changed.max())}


def rows(job: measure.Job, part: str) -> Iterator[dict[str, object]]:
  """One row per feature that the scene uses. "images" also compiles every variant, so run it
  before "times"."""
  source = ours.upload(job)
  with ours.renderer(job, source, {}) as balanced:
    variants = {s.feature: s.changes for s in SWITCHES if s.runs(balanced)}
  base = None
  for name, changes in {BASE: {}, **variants}.items():
    variant = {"variant": name, "changes": dict(changes)}
    renderer = ours.renderer(job, source, changes)
    loaded = ours.loaded(renderer, source)
    if part == "times":
      yield variant | times(loaded)
    else:
      for _ in range(measure.WARMUP_FRAMES):
        loaded.render()
      rgb = renderer.outputs.rgb
      assert rgb is not None
      images = rgb[: min(VIEWS, job.worlds)].numpy()[:, 0, ..., :3]
      base = images if base is None else base
      file = job.out / "images" / f"costs-{job.scene.name}-{job.width}x{job.height}-{job.worlds}w-{name.replace(' ', '_')}.png"
      measure.write_png(file, images[0])
      yield variant | {"image": str(file.relative_to(job.out))} | image_change(images, base)
    renderer.close()


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--scene", required=True)
  p.add_argument("--part", required=True)
  p.add_argument("--worlds", type=int, required=True)
  p.add_argument("--width", type=int, required=True)
  p.add_argument("--height", type=int, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--gpu", required=True)
  p.add_argument("--commit", required=True)
  a = p.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  job = measure.Job(scenes.load(a.scene), BASE, a.worlds, a.width, a.height, a.out)
  cell = {"scene": a.scene, "worlds": a.worlds, "width": a.width, "height": a.height, "gpu": a.gpu, "commit": a.commit}
  with (a.out / "costs.jsonl").open("a") as file:
    for row in rows(job, a.part):
      print(line := json.dumps(cell | row), flush=True)
      file.write(line + "\n")


if __name__ == "__main__":
  main()
