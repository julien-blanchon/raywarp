"""python -m benchmarks run | costs | matrix | matrix-report | robots | robots-report | temporal |
reference | report | export."""

from __future__ import annotations

import argparse
import datetime
import json
import os
import signal
import subprocess
import time
from pathlib import Path

from benchmarks import measure
from benchmarks import renderer as renderers
from benchmarks import scene as scenes

HERE = Path(__file__).parent
RESULTS = HERE / "results"
COST_PARTS = ("images", "times")
# The renderer files import `benchmarks.measure`; the safe path keeps a file such as
# renderers/newton.py from being found when it imports the package `newton`.
ENVIRONMENT = os.environ | {"PYTHONPATH": str(HERE.parent), "PYTHONSAFEPATH": "1"}


def run_cell(renderer: str, mode: str, scene: str, worlds: int, res: tuple[int, int], out: Path) -> dict[str, object]:
  """One measurement in a fresh process, as a row of `rows.jsonl`."""
  width, height = res
  name = f"{renderer}-{mode}-{scene}-{width}x{height}-{worlds}w"
  cell = {"scene": scene, "mode": mode, "worlds": worlds, "width": width, "height": height}
  date = datetime.datetime.now(datetime.UTC).isoformat(timespec="seconds")
  row: dict[str, object] = {"renderer": renderer, **cell, "date": date, "gpu": gpu(), "commit": commit()}
  image, log = out / "images" / f"{name}.png", out / "logs" / f"{name}.log"
  log.parent.mkdir(parents=True, exist_ok=True)
  options = cell | {"image": image, "started": time.time()}
  command = renderers.start(renderers.FOLDER / f"{renderer}.py") + [f"--{key}={value}" for key, value in options.items()]
  with log.open("w") as stderr:
    done = subprocess.run(command, stdout=subprocess.PIPE, stderr=stderr, text=True, check=False, env=ENVIRONMENT)
  if done.returncode == 0:
    lines = [line for line in done.stdout.splitlines() if line.startswith('{"work"')]  # libraries print to it too
    row |= json.loads(lines[-1]) | {"image": str(image.relative_to(out))}
  elif done.returncode in (-signal.SIGALRM, 128 + signal.SIGALRM):  # raywarp's own process, or through uv
    row["error"] = f"not done after {measure.TIME_LIMIT_S // 60} minutes"
  else:
    last = [line for line in log.read_text(errors="replace").splitlines() if line.strip()][-1:]
    row["error"] = last[0][:300] if last else f"exit code {done.returncode}"
  with (out / "rows.jsonl").open("a") as rows:
    rows.write(json.dumps(row) + "\n")
  return row


def gpu() -> str:
  """GPU name and driver."""
  query = ["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"]
  return subprocess.run(query, capture_output=True, text=True, check=True).stdout.splitlines()[0]


def commit() -> str:
  """The checkout's commit; `RAYWARP_COMMIT` names it where the code is a copy without git."""
  if "RAYWARP_COMMIT" in os.environ:
    return os.environ["RAYWARP_COMMIT"]
  command = ["git", "rev-parse", "--short", "HEAD"]
  return subprocess.run(command, cwd=HERE, capture_output=True, text=True, check=True).stdout.strip()


def scene_files(table: Path) -> dict[str, str]:
  """The scene files of tier "full" in `table` by name; relative paths start at this checkout."""
  lines = [line.split("\t") for line in table.read_text().splitlines() if line and not line.startswith("#")]
  return {name: str(HERE.parent / path) for name, _, tier, path in lines if tier == "full"}


def main() -> None:
  p = argparse.ArgumentParser(prog="python -m benchmarks", description=__doc__)
  commands = p.add_subparsers(dest="command", required=True)
  run = commands.add_parser("run", help="measure; several values of an option measure every combination")
  run.add_argument("--renderer", choices=renderers.names(), required=True)
  run.add_argument("--mode", nargs="+", help="default: every mode of the renderer")
  run.add_argument("--scene", nargs="+", choices=scenes.names(), required=True)
  run.add_argument("--worlds", nargs="+", type=int, required=True)
  run.add_argument("--res", nargs="+", type=measure.size, required=True, help="512 or 1920x1080")
  costs = commands.add_parser("costs", help="what each feature of raywarp's balanced preset costs, and what it changes")
  costs.add_argument("--scene", nargs="+", choices=scenes.names(), required=True)
  costs.add_argument("--worlds", nargs="+", type=int, required=True)
  costs.add_argument("--res", type=measure.size, default=(512, 512))
  costs.add_argument(
    "--part", nargs="+", choices=COST_PARTS, default=COST_PARTS, help="images compiles; times needs an idle GPU"
  )
  matrix = commands.add_parser("matrix", help="raywarp over many worlds, resolutions, cameras and outputs")
  matrix.add_argument("--scene", nargs="+", choices=scenes.names(), help="default: all")
  matrix.add_argument("--quick", action="store_true", help="1, 64 and 512 worlds at 512x512 only: the check of every decision")
  matrix.add_argument("--worlds", nargs="+", type=int, help="only the cells with these numbers of worlds")
  matrix.add_argument("--res", nargs="+", type=measure.size, help="only the cells of these sizes")
  matrix.add_argument(
    "--files", type=Path, help="one world of each scene file in this table instead: name, group, tier, path; tier full"
  )
  matrix_report = commands.add_parser("matrix-report", help="the matrix as tables, and the cells that scale badly")
  matrix_report.add_argument("--commit", help="default: this checkout's")
  matrix_report.add_argument("--baseline", help="a commit to compare with; exit code 1 when a cell got slower")
  robots = commands.add_parser("robots", help="a moving robot in many small images: each preset, with and without physics")
  robots.add_argument("--scene", nargs="+", choices=scenes.names(), default=("atelier", "franka"), help="scenes with a robot")
  robots.add_argument("--mode", nargs="+", default=("fast", "balanced"), help="a preset, or <preset>-no-shadows")
  robots.add_argument("--worlds", nargs="+", type=int, default=(64, 512, 4096, 8192, 16384))
  robots.add_argument("--res", type=measure.size, default=(128, 128))
  robots_report = commands.add_parser("robots-report", help="the robots' rows as a table")
  robots_report.add_argument("--commit", help="default: this checkout's")
  temporal = commands.add_parser("temporal", help="does raywarp's image stay calm? short films against the truth")
  temporal.add_argument("--scene", nargs="+", choices=scenes.names(), help="default: all")
  temporal.add_argument("--worlds", nargs="+", type=int, default=(1,))
  temporal.add_argument("--variant", nargs="+", default=("native", "upscaled"), help="default: both")
  temporal.add_argument("--baseline", default="", help="a commit measured before; exit code 1 when a film got less calm")
  reference = commands.add_parser(
    "reference", help="path trace a scene's .blend with Cycles, for the report's image comparison"
  )
  reference.add_argument("--scene", choices=scenes.names(), required=True)
  reference.add_argument("--res", type=measure.size, default=(512, 512))
  report = commands.add_parser("report", help="tables, charts and image comparison of the measured rows")
  for command in (run, costs, matrix, matrix_report, robots, robots_report, temporal, reference, report):
    command.add_argument("--out", type=Path, default=RESULTS)
  export = commands.add_parser("export", help="write a scene's other formats from its original")
  export.add_argument("--scene", choices=scenes.names(), required=True)
  a = p.parse_args()
  if a.command == "run":
    for scene in a.scene:
      for mode in a.mode or renderers.modes(a.renderer):
        for res in a.res:
          for worlds in a.worlds:
            print(json.dumps(run_cell(a.renderer, mode, scene, worlds, res, a.out)), flush=True)
  elif a.command == "costs":
    for scene in a.scene:
      for worlds in a.worlds:
        for part in a.part:
          options = {"scene": scene, "part": part, "worlds": worlds, "width": a.res[0], "height": a.res[1], "out": a.out}
          options |= {"gpu": gpu(), "commit": commit()}
          command = renderers.start(HERE / "costs.py") + [f"--{key}={value}" for key, value in options.items()]
          subprocess.run(command, check=True, env=ENVIRONMENT)
  elif a.command == "matrix":
    failed: list[str] = []
    listed = scene_files(a.files) if a.files else dict.fromkeys(a.scene or scenes.names(), "")
    cells = [["--worlds", *map(str, a.worlds)]] if a.worlds else []
    cells += [["--res", *(f"{width}x{height}" for width, height in a.res)]] if a.res else []
    for scene, path in listed.items():
      options = {"scene": scene, "file": path, "quick": a.quick, "out": a.out, "gpu": gpu(), "commit": commit()}
      command = renderers.start(HERE / "matrix.py") + [f"--{key}={value}" for key, value in options.items()]
      command += [word for words in cells for word in words]
      if subprocess.run(command, check=False, env=ENVIRONMENT).returncode:
        failed.append(scene)
    if failed:
      raise SystemExit(f"did not finish: {', '.join(failed)}")
  elif a.command == "matrix-report":
    from benchmarks import matrix as cells  # needs raywarp

    if cells.report(a.out, a.commit or commit(), a.baseline):
      raise SystemExit(1)
  elif a.command == "robots":
    for scene in a.scene:
      options = {"scene": scene, "res": f"{a.res[0]}x{a.res[1]}", "out": a.out, "gpu": gpu(), "commit": commit()}
      command = renderers.start(HERE / "robots.py") + [f"--{key}={value}" for key, value in options.items()]
      command += ["--mode", *a.mode, "--worlds", *map(str, a.worlds)]
      subprocess.run(command, check=True, env=ENVIRONMENT)
  elif a.command == "robots-report":
    from benchmarks import robots as robot_rows  # needs raywarp

    robot_rows.report(a.out / "robots.jsonl", a.commit or commit())
  elif a.command == "temporal":
    failed = []
    for scene in a.scene or scenes.names():
      for worlds in a.worlds:
        options = {"scene": scene, "worlds": worlds, "out": a.out, "commit": commit(), "baseline": a.baseline}
        command = renderers.start(HERE / "temporal.py") + [f"--{key}={value}" for key, value in options.items()]
        command += ["--variant", *a.variant]
        if subprocess.run(command, check=False, env=ENVIRONMENT).returncode:
          failed.append(scene)
    if failed:
      raise SystemExit(f"less calm, or did not finish: {', '.join(failed)}")
  elif a.command == "reference":
    width, height = a.res
    image = a.out / "images" / f"reference-{a.scene}-{width}x{height}.png"
    command = [*renderers.start(HERE / "reference.py"), "--scene", a.scene, "--width", str(width), "--height", str(height)]
    subprocess.run([*command, "--out", str(image)], check=True, env=ENVIRONMENT)
  elif a.command == "report":
    subprocess.run([*renderers.start(HERE / "report.py"), str(a.out)], check=True, env=ENVIRONMENT)
  else:
    from benchmarks import export as exporter  # needs raywarp and MuJoCo

    exporter.export(scenes.load(a.scene))


if __name__ == "__main__":
  main()
