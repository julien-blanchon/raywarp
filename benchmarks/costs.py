"""What each feature of raywarp's balanced preset costs in a scene: the preset with one setting
reduced at a time, its frame time and how much its image differs. `python -m benchmarks costs`
starts this file once per number of worlds and part; `report` prints the table."""

from __future__ import annotations

import argparse
import dataclasses
import json
import statistics
from collections.abc import Iterator
from pathlib import Path

import numpy as np

from benchmarks import measure
from benchmarks import scene as scenes
from benchmarks.renderers import raywarp as ours

BASE = "balanced"
VISIBLE = 8  # a pixel changed visibly when a channel differs by more than this, of 255
VIEWS = 8  # worlds compared
WARMUP_FRAMES = 4  # enough for the timing: every frame costs the same once compiled

# name: (settings, what the scene needs for them to matter)
VARIANTS: dict[str, tuple[dict[str, object], str]] = {
  "1 glass layer": ({"transparency.max_layers": 1}, "glass"),
  "2 glass layers": ({"transparency.max_layers": 2}, "glass"),
  "3 glass layers": ({"transparency.max_layers": 3}, "glass"),
  "8 glass layers": ({"transparency.max_layers": 8}, "glass"),
  "2 shadow casters": ({"shadows.max_casters": 2}, "more than 2 lights"),
  "4 shadow casters": ({"shadows.max_casters": 4}, "more than 4 lights"),
  "area lights as points": ({"lighting.area_lights": "point"}, "area lights"),
  "no indirect light": ({"gi.enabled": False}, ""),
  "no reflections": ({"reflections.enabled": False}, ""),
  "opaque glass shadows": ({"shadows.translucent": "off"}, "glass"),
  "no anti-aliasing": ({"aa.mode": "none"}, ""),
  "no contact occlusion": ({"lighting.contact_ao": 0.0}, "moving objects"),
  "plain texture filter": ({"surfaces.anisotropy": 1}, "textures"),
}


def content(source: ours.Source) -> set[str]:
  """What the scene has, in the words of `VARIANTS`."""
  has = source.gpu.capabilities
  found = {
    "": True,
    "glass": has.has_alpha or has.transmissive,
    "more than 2 lights": source.gpu.nlight > 2,
    "more than 4 lights": source.gpu.nlight > 4,
    "area lights": has.has_area_lights,
    "moving objects": source.sim is not None,
    "textures": any(dataclasses.astuple(has.textures)),
  }
  return {name for name, there in found.items() if there}


def times(loaded: measure.Loaded) -> dict[str, object]:
  intervals = measure.frame_times(loaded, WARMUP_FRAMES)
  return {"ms": round(statistics.median(intervals), 4), "intervals_ms": [round(v, 4) for v in intervals]}


def image_change(images: np.ndarray, base: np.ndarray) -> dict[str, object]:
  """How much (views, height, width, 3) uint8 `images` differ from `base`."""
  difference = np.abs(images.astype(np.int16) - base)
  changed = (difference.max(axis=-1) > VISIBLE).mean(axis=(1, 2))
  return {"mean_difference": float(difference.mean()), "changed": float(changed.mean()), "worst_view": float(changed.max())}


def rows(job: measure.Job, part: str) -> Iterator[dict[str, object]]:
  """One row per variant. "images" also compiles every variant, so run it before "times"."""
  source = ours.upload(job)
  has, base = content(source), None
  for name, (changes, needs) in {BASE: ({}, ""), **VARIANTS}.items():
    if needs not in has:
      yield {"variant": name, "skipped": f"needs {needs}, not in this scene"}
      continue
    renderer = ours.renderer(job, source, changes)
    loaded = ours.loaded(renderer, source)
    if part == "times":
      yield {"variant": name, **times(loaded)}
    else:
      for _ in range(measure.WARMUP_FRAMES):
        loaded.render()
      rgb = renderer.outputs.rgb
      assert rgb is not None
      images = rgb[: min(VIEWS, job.worlds)].numpy()[:, 0, ..., :3]
      base = images if base is None else base
      file = job.out / "images" / f"costs-{job.scene.name}-{job.width}x{job.height}-{job.worlds}w-{name.replace(' ', '_')}.png"
      measure.write_png(file, images[0])
      yield {"variant": name, "image": str(file.relative_to(job.out)), **image_change(images, base)}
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
