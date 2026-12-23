"""How raywarp's frame time and memory grow with worlds, resolution, cameras and outputs, over many
scenes: the speed check of a change. `python -m benchmarks matrix` starts this file once per scene
and appends to `matrix.jsonl`; `matrix-report` prints the tables, the cells that scale badly, and
the cells that got slower than another commit."""

from __future__ import annotations

import argparse
import dataclasses
import gc
import json
import math
import statistics
from collections.abc import Iterator
from pathlib import Path

import mujoco_warp as mjw
import warp as wp

import raywarp as rw
from benchmarks import measure
from benchmarks import scene as scenes
from benchmarks.renderers import raywarp as ours
from raywarp.viewer import scenes as viewer

MODE = "balanced"
UPSCALED = {"aa.scale": 2 / 3}
MORE_OUTPUTS = {"outputs.depth": rw.settings.DepthOutput(), "outputs.seg": rw.settings.IdOutput()}
FULL_HD, UHD = (1920, 1080), (3840, 2160)
MOST_UHD_WORLDS = 16
WARMUP_FRAMES = 2
INTERVAL_S = 0.4


@dataclasses.dataclass(frozen=True)
class Cell:
  """One measurement. `worlds` 0: as many as fit in memory, up to `MOST_UHD_WORLDS`."""

  worlds: int
  size: tuple[int, int]
  upscaled: bool = False
  cameras: int = 1
  more_outputs: bool = False  # depth and segmentation beside the color
  quick: bool = False


def square(side: int) -> tuple[int, int]:
  return side, side


CELLS = (
  *(Cell(n, square(128)) for n in (1, 64, 512, 1024, 2048, 4096)),
  *(Cell(n, square(512), quick=True) for n in (1, 64, 512)),
  *(Cell(n, FULL_HD) for n in (1, 64)),
  *(Cell(n, UHD) for n in (1, 0)),
  *(Cell(n, square(512), upscaled=True) for n in (1, 64, 512)),
  *(Cell(n, FULL_HD, upscaled=True) for n in (1, 64)),
  *(Cell(n, UHD, upscaled=True) for n in (1, 0)),
  *(Cell(n, square(side), cameras=2) for n, side in ((1024, 128), (64, 512))),
  *(Cell(n, square(side), more_outputs=True) for n, side in ((1024, 128), (64, 512))),
)


def worlds_that_fit(one_world_mb: float, free_mb: float) -> int:
  """The largest power of two whose memory fits, up to `MOST_UHD_WORLDS`."""
  fit = 1
  while fit < MOST_UHD_WORLDS and 2 * fit * one_world_mb < free_mb:
    fit *= 2
  return fit


def scene_file(name: str, file: Path) -> tuple[scenes.Scene, ours.Source]:
  """A scene without a scene.toml: seen as raywarp's viewer opens it, with automatic exposure."""
  loaded = viewer.load(viewer.file_entry(file), "cuda")
  text = {"title": name, "licence": "", "source": "", "data": str(file.parent), "original": loaded.entry.format}
  scene = scenes.Scene(name=name, **text, files={}, view=scenes.View(*loaded.view), ev100=math.nan)
  if loaded.sim is not None and not isinstance(loaded.sim, mjw.Data):
    raise TypeError(f"{file}: its simulator is not MuJoCo Warp")
  return scene, ours.Source(loaded.gpu, None, loaded.sim, None)


def source_key(job: measure.Job, source: ours.Source) -> tuple[int | None, bool]:
  """What an upload depends on: the simulated worlds, and whether it is the scene's batch file."""
  return job.worlds if source.sim is not None else None, job.worlds > 1 and "usd_batch" in job.scene.files


def rows(
  scene: scenes.Scene, cells: tuple[Cell, ...], out: Path, source: ours.Source | None = None
) -> Iterator[dict[str, object]]:
  """One row per cell, those with one world first: they use the scene's full file, the others its
  batch file. A cell that does not fit in memory gives the largest half, quarter, ... of its worlds
  that does."""
  wp.set_mempool_release_threshold("cuda", 0)  # a closed renderer's memory goes back to the device
  memory = measure.DeviceMemory()
  job = measure.Job(scene, MODE, 1, 128, 128, out)
  source = source or ours.upload(job)
  uploaded = source_key(job, source)
  one_world_mb: dict[bool, float] = {}
  todo = sorted(cells, key=lambda cell: cell.worlds != 1)
  while todo:
    cell = todo.pop(0)
    worlds = cell.worlds or worlds_that_fit(one_world_mb[cell.upscaled], 0.9 * memory.free_mb())
    job = dataclasses.replace(job, worlds=worlds, width=cell.size[0], height=cell.size[1])
    if source_key(job, source) != uploaded:
      source, uploaded = ours.upload(job), source_key(job, source)
    gc.collect()
    wp.synchronize_device("cuda")
    before = memory.restart()
    row: dict[str, object] = {**dataclasses.asdict(cell), "worlds": worlds}
    try:
      changes = (UPSCALED if cell.upscaled else {}) | (MORE_OUTPUTS if cell.more_outputs else {})
      renderer = ours.renderer(job, source, changes, cell.cameras)
      intervals = measure.frame_times(ours.loaded(renderer, source), WARMUP_FRAMES, INTERVAL_S)
      memory_mb = memory.peak_mb - before
      renderer.close()
      del renderer  # it holds its scene, which the next cell may replace
    except (RuntimeError, ValueError) as error:
      yield row | {"error": str(error)[:300]}
      half = dataclasses.replace(cell, worlds=worlds // 2)
      if "allocate" in str(error) and worlds > 1 and half not in cells:
        todo.insert(0, half)
      continue
    if worlds == 1 and cell.size == UHD:
      one_world_mb[cell.upscaled] = memory_mb
    yield row | {
      "ms": round(statistics.median(intervals), 4),
      "intervals_ms": [round(v, 4) for v in intervals],
      "memory_mb": round(memory_mb),
      "scene_mb": round(before - memory.idle_mb),
    }


type Key = tuple[str, int, tuple[int, int], bool, int, bool]


def key(row: dict) -> Key:
  return row["scene"], row["worlds"], tuple(row["size"]), row["upscaled"], row["cameras"], row["more_outputs"]


def read(file: Path, commit: str) -> dict[Key, dict]:
  """The newest row of every cell of `commit`."""
  data = (json.loads(line) for line in file.read_text().splitlines())
  return {key(row): row for row in data if row["commit"] == commit}


def growth(cells: dict[Key, dict]) -> list[tuple[float, str]]:
  """(cost against proportional, what), worst first. 1.0: twice the worlds, pixels or cameras take
  twice the time."""
  found = []
  for (scene, worlds, size, upscaled, cameras, more), row in cells.items():
    if "error" in row:
      continue
    name = f"{scene}{', upscaled' if upscaled else ''}"

    def against(other: Key, what: str, times: float, row: dict = row) -> None:
      base = cells.get(other)
      if base is not None and "error" not in base:
        found.append((row["ms"] / base["ms"] / times, what))

    if cameras > 1:
      against((scene, worlds, size, upscaled, 1, more), f"{name}, {cameras} cameras at {worlds} x {size[0]}x{size[1]}", cameras)
      continue
    if more:
      against((scene, worlds, size, upscaled, 1, False), f"{name}, depth and labels at {worlds} x {size[0]}x{size[1]}", 1.0)
      continue
    fewer = [k for k in cells if k[0] == scene and k[1] < worlds and k[2:] == (size, upscaled, 1, False)]
    if fewer:
      base = max(fewer, key=lambda k: k[1])
      against(base, f"{name}, {size[0]}x{size[1]}: {base[1]} to {worlds} worlds", worlds / base[1])
    smaller = [k for k in cells if k[:2] == (scene, worlds) and k[3:] == (upscaled, 1, False) and k[2][0] < size[0]]
    if smaller:
      base = max(smaller, key=lambda k: k[2][0])
      pixels = size[0] * size[1] / (base[2][0] * base[2][1])
      against(base, f"{name}, {worlds} worlds: {base[2][0]}x{base[2][1]} to {size[0]}x{size[1]}", pixels)
  return sorted(found, reverse=True)


def label(cell: Key) -> str:
  scene, worlds, size, upscaled, cameras, more = cell
  notes = ((upscaled, "upscaled"), (cameras > 1, f"{cameras} cameras"), (more, "depth and labels"))
  return " ".join([scene, str(worlds), f"{size[0]}x{size[1]}", *(text for there, text in notes if there)])


def print_goals(cells: dict[Key, dict], goals: dict[str, float]) -> None:
  """How far each cell is from its goal in ms per frame: native images first, then upscaled ones."""
  print("\n| Cell | ms per frame | Goal | Time against goal |\n|---|---|---|---|")
  for cell, row in sorted(cells.items(), key=lambda item: (item[0][3], item[0])):
    goal = goals.get(label(cell))
    if goal is not None and "error" not in row:
      print(f"| {label(cell)} | {row['ms']:.2f} | {goal} | {row['ms'] / goal:.2f}x |")


def report(results: Path, commit: str, baseline: str | None, limit: float = 1.03) -> list[str]:
  """Prints the measurements of `commit`; returns the cells more than `limit` times slower than
  `baseline`. `goals.json` in `results` ({cell: ms per frame}) adds a table against goals."""
  file, goals = results / "matrix.jsonl", results / "goals.json"
  cells = read(file, commit)
  print("| Cell | ms per frame | ms per world | Megapixels/s | Memory |\n|---|---|---|---|---|")
  for cell, row in sorted(cells.items()):
    if "error" in row:
      print(f"| {label(cell)} | failed: {row['error']} | - | - | - |")
      continue
    _, worlds, size, _, cameras, _ = cell
    speed = worlds * cameras * size[0] * size[1] / 1e3 / row["ms"]
    print(f"| {label(cell)} | {row['ms']:.2f} | {row['ms'] / worlds:.4f} | {speed:,.0f} | {row['memory_mb'] / 1024:.2f} GB |")
  if goals.exists():
    print_goals(cells, json.loads(goals.read_text()))
  print("\nCost against proportional growth, above 1.05, worst first:")
  for cost, what in growth(cells):
    if cost > 1.05:
      print(f"  {cost:.2f}x  {what}")
  if baseline is None:
    return []
  before = {cell: row for cell, row in read(file, baseline).items() if "error" not in row and cell in cells}
  slower = [
    f"{label(cell)}: {row['ms']} ms -> {cells[cell].get('ms', 'failed')}"
    for cell, row in before.items()
    if "error" in cells[cell] or cells[cell]["ms"] > limit * row["ms"]
  ]
  print(f"\nMore than {limit - 1:.0%} slower than {baseline}: {len(slower)} of {len(before)} cells")
  print("\n".join(slower))
  return slower


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--scene", required=True)
  p.add_argument("--file", required=True, help="the scene file of a scene without a scene.toml, or empty")
  p.add_argument("--quick", required=True, choices=("True", "False"))
  p.add_argument("--worlds", nargs="+", type=int, help="only these cells")
  p.add_argument("--res", nargs="+", type=measure.size, help="only these cells")
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--gpu", required=True)
  p.add_argument("--commit", required=True)
  a = p.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  cells = tuple(
    cell
    for cell in CELLS
    if (cell.quick or a.quick == "False") and (not a.worlds or cell.worlds in a.worlds) and (not a.res or cell.size in a.res)
  )
  if a.file:
    cells = (Cell(1, square(512)),)
  scene, source = scene_file(a.scene, Path(a.file)) if a.file else (scenes.load(a.scene), None)
  with (a.out / "matrix.jsonl").open("a") as file:
    for row in rows(scene, cells, a.out, source):
      print(line := json.dumps({"scene": a.scene, "gpu": a.gpu, "commit": a.commit} | row), flush=True)
      file.write(line + "\n")


if __name__ == "__main__":
  main()
