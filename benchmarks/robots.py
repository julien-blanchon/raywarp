"""Robot learning: images per second at a small resolution over many worlds, for each preset, with
and without the physics step. `python -m benchmarks robots` starts this file once per scene, appends
to `robots.jsonl` and saves the first and the last world's image; `robots-report` prints the table.

MuJoCo Warp simulates the arm, which swings in every world at another moment, and raywarp draws it
at its new pose. A row is an error when the arm did not move, when the image did not change, or when
it is blank."""

from __future__ import annotations

import argparse
import dataclasses
import fnmatch
import gc
import importlib.metadata
import json
import math
import statistics
from collections.abc import Callable, Iterator
from pathlib import Path

import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

import raywarp as rw
from benchmarks import measure
from benchmarks import scene as scenes
from benchmarks.renderers import raywarp as ours

NO_SHADOWS = "-no-shadows"  # after a mode's name
MODES = tuple(mode + shadows for mode in ("fast", "balanced", "quality") for shadows in ("", NO_SHADOWS))
SWING = 0.3  # of the first joint, radians to each side
SWING_S = 1.0  # of simulated time, there and back
MOVED = 0.01  # radians, on average over the worlds
INTERVAL_S = 0.4
PACKAGES = ("raywarp", "warp-lang", "mujoco", "mujoco-warp")


@wp.kernel
def swing(time: wp.array[float], start: float, control: wp.array2d[float]) -> None:
  """The first motor's target; every world is at another point of the swing."""
  world = wp.tid()
  control[world, 0] = start + SWING * wp.sin(wp.TAU * time[world] / SWING_S + float(world))


@wp.kernel
def follow(
  body_pos: wp.array2d[wp.vec3],
  body_rot: wp.array2d[wp.mat33],
  base: wp.vec3,
  body: wp.array[int],
  local_pos: wp.array[wp.vec3],
  local_rot: wp.array[wp.mat33],
  pos: wp.array2d[wp.vec3],
  rot: wp.array2d[wp.mat33],
) -> None:
  """The pose of every object of the robot, from the body it is fixed to."""
  world, i = wp.tid()
  turned = body_rot[world, body[i]]
  pos[world, i] = base + body_pos[world, body[i]] + turned @ local_pos[i]
  rot[world, i] = turned @ local_rot[i]


def simulated(scene: scenes.Scene) -> tuple[mujoco.MjModel, mujoco.MjData]:
  """The scene's robot as it starts, its motors holding it there."""
  robot = scene.robot
  if robot is None and scene.original != "mjcf":
    raise ValueError(f"scene {scene.name} has no robot")
  model = mujoco.MjModel.from_xml_path(str((scenes.load(robot.model) if robot else scene).file("mjcf")))
  data = mujoco.MjData(model)
  mujoco.mj_resetDataKeyframe(model, data, 0)
  if robot:
    data.qpos[:] = robot.joints
    for motor in np.flatnonzero(model.actuator_trntype == mujoco.mjtTrn.mjTRN_JOINT):
      data.ctrl[motor] = data.qpos[model.jnt_qposadr[model.actuator_trnid[motor, 0]]]
  mujoco.mj_forward(model, data)
  return model, data


def bodies(model: mujoco.MjModel) -> np.ndarray:
  """The body of each visual mesh, which are the objects of the robot in a USD scene."""
  mesh = model.geom_type == mujoco.mjtGeom.mjGEOM_MESH
  return model.geom_bodyid[mesh & (model.geom_contype == 0) & (model.geom_conaffinity == 0)]


def follower(
  robot: scenes.Robot, renderer: rw.Renderer, model: mujoco.MjModel, start: mujoco.MjData, sim: mjw.Data
) -> Callable[[], None]:
  """What moves the robot's objects of a USD scene to where the simulation has them."""
  tables = [renderer.per_world.columns(f"instance.{field}", [robot.usd.format("*")]) for field in ("pos", "rot")]
  meshes = bodies(model)
  order = [i for name in tables[0].names for i in range(len(meshes)) if fnmatch.fnmatchcase(name, robot.usd.format(i))]
  if sorted(order) != list(range(len(meshes))) or len(order) != len(tables[0].names):
    raise ValueError(f"{robot.usd}: {len(tables[0].names)} objects for the {len(meshes)} meshes of {robot.model}")
  body = meshes[order]
  pos, rot = (table.numpy()[0] for table in tables)
  body_rot = start.xmat[body].reshape(-1, 3, 3)
  local_pos = np.einsum("nji,nj->ni", body_rot, pos - np.array(robot.base) - start.xpos[body])
  local_rot = np.einsum("nji,njk->nik", body_rot, rot.reshape(-1, 3, 3))
  fixed = [wp.array(body, dtype=int), wp.array(local_pos, dtype=wp.vec3), wp.array(local_rot, dtype=wp.mat33)]
  new = [wp.empty(tables[0].shape, dtype=kind) for kind in (wp.vec3, wp.mat33)]

  def move() -> None:
    wp.launch(follow, tables[0].shape, [sim.xpos, sim.xmat, wp.vec3(*robot.base), *fixed], new)
    for table, values in zip(tables, new, strict=True):
      table.assign(values)

  return move


def rows(scene: scenes.Scene, modes: list[str], worlds: list[int], size: tuple[int, int], out: Path) -> Iterator[dict]:
  """One row per mode and number of worlds. A mode ends at the first number that does not fit in
  memory."""
  wp.set_mempool_release_threshold("cuda", 0)  # a closed renderer's memory goes back to the device
  memory = measure.DeviceMemory()
  model, start = simulated(scene)
  static = None
  for mode in modes:
    for count in sorted(worlds):
      preset = mode.removesuffix(NO_SHADOWS)
      image = out / "images" / f"robots-{scene.name}-{mode}-{size[0]}x{size[1]}-{count}w.png"
      job = measure.Job(scene, preset, count, *size, image)
      row = {"mode": mode, "worlds": count, "size": size, "work": ours.MODES[preset] + (", no shadows" * (mode != preset))}
      gc.collect()
      wp.synchronize_device("cuda")
      before = memory.restart()
      try:
        static = static or ours.upload(dataclasses.replace(job, worlds=2))  # 2: the batch file
        yield row | measured(job, static, mode != preset, model, start) | {"memory_mb": round(memory.peak_mb - before)}
      except (RuntimeError, ValueError) as error:
        yield row | {"error": str(error)[:300]}
        if "allocate" in str(error):
          break


def measured(
  job: measure.Job, static: ours.Source, no_shadows: bool, model: mujoco.MjModel, start: mujoco.MjData
) -> dict[str, object]:
  """The measured part of a row: `ms` to draw, `step_ms` to take a physics step and draw."""
  simulation, sim = mjw.put_model(model), mjw.put_data(model, start, nworld=job.worlds)
  robot = job.scene.robot
  source = dataclasses.replace(static, sim=None if robot else sim)
  per_world = rw.PerWorld(pose=[robot.usd.format("*")]) if robot else None
  renderer = ours.renderer(job, source, {"shadows.enabled": False} if no_shadows else {}, per_world=per_world)
  try:
    move = follower(robot, renderer, model, start, sim) if robot else None

    def step() -> None:
      wp.launch(swing, job.worlds, [sim.time, float(start.ctrl[0])], [sim.ctrl])
      mjw.step(simulation, sim)
      if move:  # raywarp reads an MJCF scene's poses itself
        move()

    step()  # compiles
    with wp.ScopedCapture() as capture:
      step()
    drawn = ours.loaded(renderer, source)

    def step_and_draw() -> None:
      wp.capture_launch(capture.graph)
      drawn.render()

    drawn.render()
    first = drawn.image()
    stepped = measure.frame_times(dataclasses.replace(drawn, render=step_and_draw), interval_s=INTERVAL_S)
    only = measure.frame_times(drawn, 2, INTERVAL_S)  # it has settled
    turned = float(np.abs(sim.qpos.numpy() - start.qpos).max(axis=1).mean())
    rgb = renderer.outputs.rgb
    if rgb is None:
      raise RuntimeError("the renderer has no color output")
    images = np.stack([rgb[world, 0].numpy()[..., :3] for world in (0, job.worlds - 1)])
  finally:
    renderer.close()
  measure.write_png(job.out, np.concatenate(images, axis=1))
  if not (math.isfinite(turned) and turned > MOVED):
    raise ValueError(f"the robot moved by {turned:.4f} radians")
  if images.std(axis=(1, 2, 3)).min() < measure.BLANK_STD:
    raise ValueError("the image is blank")
  if (images[0] == first).all():
    raise ValueError("the robot moved, its image did not")
  ms, step_ms = statistics.median(only), statistics.median(stepped)
  return {
    "ms": round(ms, 4),
    "step_ms": round(step_ms, 4),
    "intervals_ms": [round(v, 4) for v in only],
    "step_intervals_ms": [round(v, 4) for v in stepped],
    "versions": {name: importlib.metadata.version(name) for name in PACKAGES},
  }


def report(file: Path, commit: str) -> None:
  """Prints the newest rows of `commit`: a table, what each mode draws, and the versions."""
  read = [row for line in file.read_text().splitlines() if (row := json.loads(line))["commit"] == commit]
  if not read:
    raise SystemExit(f"{file} has no row of commit {commit}")
  newest = {(row["scene"], row["mode"], tuple(row["size"]), row["worlds"]): row for row in read}
  best: dict[tuple, float] = {}
  for cell, row in newest.items():
    if "error" not in row:
      best[cell[:3]] = max(best.get(cell[:3], 0.0), row["worlds"] / row["ms"])
  print("| Scene | Preset | Size | Worlds | Images/s | with physics | ms per frame | with physics | Memory |")
  print("|---|---|---|---|---|---|---|---|---|")
  for (scene, mode, size, worlds), row in sorted(newest.items()):
    cells = f"| {scene} | {mode} | {size[0]}x{size[1]} | {worlds} |"
    if "error" in row:
      print(f"{cells} failed: {row['error']} | | | | |")
      continue
    rate, stepped = worlds * 1e3 / row["ms"], worlds * 1e3 / row["step_ms"]
    peak = " (peak)" if worlds / row["ms"] == best[scene, mode, size] else ""
    times = f"{row['ms']:.2f} | {row['step_ms']:.2f}"
    print(f"{cells} {rate:,.0f}{peak} | {stepped:,.0f} | {times} | {row['memory_mb'] / 1024:.1f} GB |")
  print()
  for mode, work in {mode: row["work"] for (_, mode, _, _), row in sorted(newest.items())}.items():
    print(f"- {mode}: {work}")
  print(f"- {read[-1]['gpu']}; " + "; ".join({str(row["versions"]) for row in newest.values() if "versions" in row}))


def main() -> None:
  p = argparse.ArgumentParser()
  p.add_argument("--scene", required=True)
  p.add_argument("--mode", nargs="+", required=True, choices=MODES)
  p.add_argument("--worlds", nargs="+", type=int, required=True)
  p.add_argument("--res", type=measure.size, required=True)
  p.add_argument("--out", type=Path, required=True)
  p.add_argument("--gpu", required=True)
  p.add_argument("--commit", required=True)
  a = p.parse_args()
  a.out.mkdir(parents=True, exist_ok=True)
  with (a.out / "robots.jsonl").open("a") as file:
    for row in rows(scenes.load(a.scene), a.mode, a.worlds, a.res, a.out):
      print(line := json.dumps({"scene": a.scene, "gpu": a.gpu, "commit": a.commit} | row), flush=True)
      file.write(line + "\n")
      file.flush()


if __name__ == "__main__":
  main()
