"""Edits scenes as a user does and compares every image with a new process.

  uv run python -m reliability.edits COMMAND LIST --work DIR [--scenes NAME ...] [--tier core]

  check   every edit once: the image, the undo, mistakes
  open    many scenes in one process: a move, a material, back
  time    every edit of `check` again, --repeat times: the seconds
  endure  --count random edits, then ten in a second: memory and the last image
  table   what they found, as Markdown

LIST: a line a scene, tab separated: name, "core" or "full", file, view as [eye, target, fovy] (none: the scene's camera).
DIR gets links to the scenes' files, the edited ones, and a line in DIR/COMMAND.jsonl for every edit."""

from __future__ import annotations

import argparse
import dataclasses
import json
import os
import random
import shutil
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any, final

import numpy as np

from raywarp_live import cli
from reliability.files import Camera, Edit, Entry, Mirror, Plan, entries, view
from reliability.live import Dead, Live

ALL = "move,camera,material,texture,add,delete,light,lower move,lower points,values,mistakes"
FEW = "move,material"
_KERNELS = ("ptx", "optix")  # of a cache folder: programs, nothing of a scene


@final
class Bench:
  """One scene in its folder of the work directory."""

  def __init__(self, entry: Entry, args: argparse.Namespace, command: str) -> None:
    """Nothing is written yet."""
    self.entry, self.args, self.command = entry, args, command
    self.wrong = False
    self.folder: Path = args.work / entry.name
    self.shots = self.folder / "shots"
    self.new, self.live = Mirror(self.folder / "new"), Mirror(self.folder / "live")

  def row(self, **values: object) -> None:
    """Adds a line of results; `wrong` remembers a bad one."""
    undo = values.get("undo")
    self.wrong |= not values.get("ok", True) or (isinstance(undo, dict) and not undo.get("ok", True))
    line = json.dumps({"scene": self.entry.name, **values})
    with (self.args.work / f"{self.command}.jsonl").open("a") as file:
      file.write(line + "\n")
    print(line[:400], flush=True)

  def run(self, *command: str, cache: Path | None = None) -> str:
    """Runs a module of this folder in a new process; its output, or RuntimeError."""
    env = dict(os.environ) if cache is None else {**os.environ, "RAYWARP_CACHE_DIR": str(cache)}
    done = subprocess.run([sys.executable, "-m", *command], capture_output=True, text=True, env=env, timeout=1500)
    if done.returncode:
      raise RuntimeError(f"{command[0]} ended with code {done.returncode}: {(done.stderr or done.stdout)[-800:]}")
    return done.stdout

  def plan(self, kinds: str) -> Plan:
    """The scene's edits, chosen once."""
    path = self.folder / "plan.json"
    if not path.exists():
      if self.folder.exists():
        shutil.rmtree(self.folder)
      self.shots.mkdir(parents=True)
      self.run("reliability.plan", str(self.args.list), self.entry.name, str(self.folder), kinds)
    return Plan.load(path)

  def set(self, mirror: Mirror, plan: Plan, edit: Edit | None, *, before: bool = False) -> list[str]:
    """Saves the files of `edit` (None: of the scene; `before`: of the state before it), and the originals of all
    other files edited so far, the root file last; what it wrote."""
    want: dict[str, str | None] = {} if edit is None else {**edit.before, **({} if before else edit.files)}
    state = self.folder / f"{mirror.root.name}.json"
    now: dict[str, str | None] = json.loads(state.read_text()) if state.exists() else {}
    names = [name for name in {**now, **want} if now.get(name, "") != want.get(name, "")]
    for name in sorted(names, key=lambda name: name == plan.root):
      if name in want:
        source = want[name]
        data = None if source is None else Path(source).read_bytes()
      elif name == plan.root:
        data = (self.folder / "root").read_bytes()
      else:
        data = Path(name).read_bytes() if Path(name).exists() else None
      mirror.save(Path(name), data, in_place=edit is not None and edit.in_place)
    state.write_text(json.dumps(want))
    return names

  def cache(self, name: str) -> Path:
    """A cache folder of this scene alone, which shares only the kernels with the others."""
    cache = self.folder / name
    cache.mkdir(exist_ok=True)
    shared = Path(os.environ["RAYWARP_CACHE_DIR"])
    for kernel in _KERNELS:
      (shared / kernel).mkdir(parents=True, exist_ok=True)
      (cache / kernel).is_symlink() or (cache / kernel).symlink_to(shared / kernel)
    return cache

  def shot(self, name: str, plan: Plan, camera: Camera | None = None) -> np.ndarray:
    """The image a new process renders of the files as they are in `new`, without a cache of any scene."""
    out = self.shots / f"{name}.npy"
    if not out.exists():
      cache = self.cache("cache")
      try:
        look = json.dumps([*self.args.size, dict(self.args.set)])
        shown = json.dumps(plan.camera if camera is None else camera)
        self.run("reliability.fresh", str(self.new.of(Path(plan.root))), shown, look, str(out), cache=cache)
      finally:
        shutil.rmtree(cache)
    return np.load(out)

  def choose(self, plan: Plan) -> list[tuple[Edit, str]]:
    """One edit of each kind that shows in the image (else the last tried), and the name of its image."""
    (self.folder / "root").exists() or shutil.copy(self.new.of(Path(plan.root)), self.folder / "root")
    self.live.save(Path(plan.root), (self.folder / "root").read_bytes())
    if self.entry.path.suffix.lower() == ".gltf":
      self.live.own(self.entry.path)
    first = self.shot("first", plan)
    chosen: dict[str, tuple[Edit, str]] = {}
    shows: set[str] = set()
    for k, edit in enumerate(plan.edits):
      if edit.wrong:
        chosen[edit.kind] = edit, ""
      elif edit.kind not in shows:
        old = first
        if edit.before:
          self.set(self.new, plan, edit, before=True)
          old = self.shot(f"before{k}", plan)
        self.set(self.new, plan, edit)
        new = self.shot(f"edit{k}", plan, edit.look)
        chosen[edit.kind] = edit, f"edit{k}"
        if not np.array_equal(old, new):
          shows.add(edit.kind)
    self.set(self.new, plan, None)
    for kind, (edit, _) in chosen.items():
      if not (edit.wrong or edit.quiet) and kind not in shows:
        self.row(kind=kind, what=edit.what, ok=False, error="nothing to see in any edit of this kind")
    return list(chosen.values())

  def start(self, plan: Plan, cache: Path | None = None) -> Live:
    """Holds the scene with its files as they came; `cache`: with another cache folder."""
    self.set(self.live, plan, None)
    place = self.live.of(Path(plan.root))
    more = [f"--size={self.args.size[0]}x{self.args.size[1]}", *(f"--set={k}={json.dumps(v)}" for k, v in self.args.set)]
    return Live(place, plan.camera, more, self.folder / "live.png", f"{self.entry.name}-{os.getpid()}", cache)


def compared(image: np.ndarray, right: np.ndarray) -> dict[str, object]:
  """Whether two images are the same, else how they differ."""
  if np.array_equal(image, right):
    return {"ok": True}
  gap = np.abs(image.astype(int) - right.astype(int)).max(axis=-1)
  return {"ok": False, "error": f"another image: {(gap > 0).mean():.2%} of the pixels, by up to {gap.max()} of 255"}


def _told(answer: dict[str, object]) -> dict[str, object]:
  """What a row says of an answer."""
  return {key: answer[key] for key in ("way", "why", "after", "seconds", "compiled", "warnings", "error") if answer.get(key)}


def check(bench: Bench) -> None:
  """Every edit once: its image, the image after the undo, and what a mistake does."""
  plan = bench.plan(ALL)
  chosen = bench.choose(plan)
  first = bench.shot("first", plan)
  live = bench.start(plan)
  try:
    bench.row(kind="open", what=str(live.first.get("error", "")), **{**_told(live.first), **_same(live, live.first, first)})
    for edit, name in chosen:
      try:
        (_mistake if edit.wrong else _edited)(bench, plan, live, edit, name, first)
      except Dead as error:
        bench.row(kind=edit.kind, what=edit.what, ok=False, error=f"the session is dead: {error}")
        live.__exit__()
        live = bench.start(plan)
  finally:
    live.__exit__()
  bench.row(kind="done", ok=True)


def _same(live: Live, answer: dict[str, object], right: np.ndarray) -> dict[str, object]:
  """Whether `answer` is good and its image right."""
  return compared(live.image(), right) if answer["ok"] else {"ok": False, "error": answer["error"]}


def _until(live: Live, right: np.ndarray) -> dict[str, object]:
  """The answer to files just saved: the first with the right image, else the last one."""
  start = time.perf_counter()
  answer = live.answer(start)
  if answer["ok"] and np.array_equal(live.image(), right):
    return answer
  return live.settled(start, answer)


def _edited(bench: Bench, plan: Plan, live: Live, edit: Edit, name: str, first: np.ndarray) -> None:
  """An edit and its undo."""
  if edit.before:
    bench.set(bench.live, plan, edit, before=True)
    live.settled(time.perf_counter())
  if edit.look:
    answer = live.look(edit.look)
  else:
    bench.set(bench.live, plan, edit)
    answer = _until(live, bench.shot(name, plan))
  result = {**_told(answer), **_same(live, answer, bench.shot(name, plan, edit.look))}
  if edit.look:
    back = live.look(plan.camera)
  else:
    bench.set(bench.live, plan, None)
    back = _until(live, first)
  undo = {**_told(back), **_same(live, back, first)}
  bench.row(kind=edit.kind, what=edit.what, **result, undo=undo)


def _mistake(bench: Bench, plan: Plan, live: Live, edit: Edit, _: str, first: np.ndarray) -> None:
  """An edit that cannot be read, and the file made good again."""
  kept = live.out.read_bytes()
  if edit.in_place and (links := [name for name in edit.files if bench.live.of(Path(name)).is_symlink()]):
    for name in links:  # the same content in a file of its own
      bench.live.save(Path(name), Path(name).read_bytes())
    live.settled(time.perf_counter())
  bench.set(bench.live, plan, edit)
  answer = live.settled(time.perf_counter())
  wrong = []
  if answer["ok"]:
    wrong.append(f"no error: {answer.get('warnings')}")
  if live.out.read_bytes() != kept:
    wrong.append("the last good image is gone")
  bench.set(bench.live, plan, None)
  back = _until(live, first)
  undo = {**_told(back), **_same(live, back, first)}
  bench.row(kind=edit.kind, what=edit.what, message=answer.get("error"), ok=not wrong, error="; ".join(wrong), undo=undo)


def _forget(cache: Path, keep: set[Path] | None) -> set[Path]:
  """The files of a cache folder that belong to a scene; those not in `keep` go (None: all stay)."""
  files = {path for part in cache.iterdir() if part.name not in _KERNELS for path in part.rglob("*") if path.is_file()}
  for path in files - keep if keep is not None else ():
    path.unlink()
  return files if keep is None else keep


def _restart(bench: Bench, plan: Plan, cache: Path) -> float:
  """The seconds a new process needs for the scene as `bench.new` holds it."""
  start = time.perf_counter()
  shown = json.dumps(plan.camera), json.dumps([*bench.args.size, dict(bench.args.set)])
  bench.run("reliability.fresh", str(bench.new.of(Path(plan.root))), *shown, str(bench.folder / "new.npy"), cache=cache)
  return round(time.perf_counter() - start, 3)


def _restarts(bench: Bench, plan: Plan, edit: Edit, cache: Path, known: set[Path] | None) -> list[float]:
  """The seconds of new processes for one edit, each as if its values were never seen."""
  bench.set(bench.new, plan, edit)
  seconds = []
  for _ in range(bench.args.repeat):
    _forget(cache, known)
    seconds.append(_restart(bench, plan, cache))
  bench.set(bench.new, plan, None)
  return seconds


def measure(bench: Bench) -> None:
  """The seconds of every edit of `check`, several times in one session, each time as if its values were never seen: what
  raywarp kept of them on disk (indirect light, textures, MDL materials) goes first. An undo finds what it needs.
  `restart`: the seconds a new process needs for the same edit, with the same files on disk."""
  plan = Plan.load(bench.folder / "plan.json")
  only = bench.args.kinds.split(",") if bench.args.kinds else None
  chosen = [(edit, name) for edit, name in bench.choose(plan) if not edit.wrong and (only is None or edit.kind in only)]
  cache, listed = bench.cache("cache_time"), bench.folder / "cache_time.txt"

  # The files of the scene as it came.
  first = {Path(line) for line in listed.read_text().splitlines()} if listed.exists() else None
  _forget(cache, first)
  with bench.start(plan, cache) as live:
    bench.row(kind="open", ok=live.first["ok"], times=[_told(live.first)])
    _restart(bench, plan, cache)
    first = _forget(cache, first)
    listed.write_text("\n".join(map(str, first)))
    for edit, _ in chosen:
      times, undo = [], []
      if edit.before:
        bench.set(bench.live, plan, edit, before=True)
        live.settled(time.perf_counter())
      known = _forget(cache, None) if edit.before else first
      for _ in range(bench.args.repeat):
        for look, state, before, into in ((edit.look, edit, False, times), (edit.look and plan.camera, edit, True, undo)):
          if look:
            answer = live.look(look)
          else:
            if not before:
              _forget(cache, known)
            bench.set(bench.live, plan, state, before=before)
            start = time.perf_counter()
            answer = live.answer(start) if bool(edit.before) or len({**edit.files}) == 1 else live.settled(start)
          into.append(_told(answer))
      bench.set(bench.live, plan, None)
      if edit.before:
        live.settled(time.perf_counter())
      new = _restarts(bench, plan, edit, cache, known) if not edit.look and not edit.before else []
      ok = all("error" not in t for t in times + undo)
      bench.row(kind=edit.kind, what=edit.what, ok=ok, times=times, undo=undo, restart=new)
  bench.row(kind="done", ok=True)


def endure(bench: Bench) -> None:
  """Many random edits in one session, then ten in a second."""
  plan = Plan.load(bench.folder / "plan.json")
  states: list[tuple[Edit | None, str]] = [(None, "first")]
  states += [(edit, name) for edit, name in bench.choose(plan) if not (edit.wrong or edit.look)]
  rights = {name: bench.shot(name, plan) for _, name in states}
  pick = random.Random(7)
  now = "first"
  bad: list[str] = []
  answers: list[dict[str, Any]] = []
  with bench.start(plan) as live:
    for k in range(bench.args.count + 1):
      if k % 50 == 0:
        cache = sum(f.stat().st_size for f in Path(os.environ["RAYWARP_CACHE_DIR"]).rglob("*") if f.is_file())
        last = [{"after": answer["after"], **answer["seconds"]} for answer in answers[-50:] if answer["ok"]]
        median = {part: round(float(np.median([one.get(part, 0.0) for one in last])), 3) for part in (last[0] if last else ())}
        bench.row(kind="memory", after=k, **live.memory(), cache=cache // 2**20, median=median, ok=not bad, bad=bad[:5])
      edit, name = pick.choice([state for state in states if state[1] != now])
      bench.set(bench.live, plan, edit)
      answer = _until(live, rights[name])
      answers.append(answer)
      result = _same(live, answer, rights[name])
      if not result["ok"]:
        bad.append(f"edit {k}, {now} to {name}: {result['error']}")
      now = name
    for _ in range(5):
      start = time.perf_counter()
      for k in range(10):
        edit, name = pick.choice([state for state in states if state[1] != now])
        bench.set(bench.live, plan, edit)
        now = name
        time.sleep(max(0.0, start + 0.1 * (k + 1) - time.perf_counter()))
      answer = live.settled(start)
      bench.row(kind="fast edits", what=f"the last: {now}", **{**_told(answer), **_same(live, answer, rights[now])})
  bench.row(kind="done", ok=not bad)


def opened(benches: list[Bench]) -> None:
  """All scenes one after the other in this process: open, move, material, back, close."""
  from raywarp_live.session import Look, Session

  for bench in benches:
    try:
      plan = bench.plan(FEW)
      chosen = bench.choose(plan)
      bench.set(bench.live, plan, None)
      with Session(bench.live.of(Path(plan.root)), Look(view(plan.camera), bench.args.size, dict(bench.args.set))) as session:
        seen = False
        for edit, name in [(None, "first"), *chosen, (None, "first")]:
          bench.set(bench.live, plan, edit)
          answer = session.render()
          assert session.image is not None
          kind = edit.kind if edit else "undo" if seen else "open"
          seen = True
          told = {k: v for k, v in dataclasses.asdict(answer).items() if v}
          bench.row(kind=kind, what=edit.what if edit else "", **{**told, **compared(session.image, bench.shot(name, plan))})
      bench.row(kind="done", ok=True)
    except Exception as error:  # noqa: BLE001  # one scene's failure is a result
      bench.row(kind="scene", ok=False, error=f"{type(error).__name__}: {error}"[-900:])
      traceback.print_exc()


def table(work: Path) -> None:
  """Prints what the commands found."""
  rows = {
    name: [json.loads(line) for line in path.open()] if (path := work / f"{name}.jsonl").exists() else [] for name in _TABLES
  }
  for name, show in _TABLES.items():
    if rows[name]:
      show(rows[name])


def _by_scene(rows: list[dict[str, object]]) -> dict[str, list[dict[str, object]]]:
  """The rows of each scene."""
  scenes: dict[str, list[dict[str, object]]] = {}
  for row in rows:
    scenes.setdefault(str(row["scene"]), []).append(row)
  return scenes


def _table_check(rows: list[dict[str, object]]) -> None:
  """A line a scene, a column a kind: "ok" or a number of a note below."""

  def column(row: dict[str, object]) -> str:
    kind = str(row["kind"])
    single = kind.startswith(("material ", "light ")) and kind != "material value"
    return f"{kind.split()[0]}: each value" if single else kind

  kinds = list(dict.fromkeys(column(row) for row in rows if row["kind"] not in ("done", "scene")))
  notes: list[str] = []
  print("| Scene | " + " | ".join(kinds) + " |\n" + "| --- " * (len(kinds) + 1) + "|")
  for scene, mine in _by_scene(rows).items():
    cells = dict.fromkeys(kinds, "-")
    for row in mine:
      undo = row.get("undo")
      faults = [str(row.get("error"))] * (not row["ok"])
      faults += [f"undo: {undo['error']}"] if isinstance(undo, dict) and not undo["ok"] else []
      kind = column(row)
      if faults:
        notes.append(f"{scene}, {row['kind']} ({row.get('what', '')}): {'; '.join(faults)}")
        cells[kind] = f"**{len(notes)}**"
      elif cells.get(kind) == "-":
        cells[kind] = "ok"
    print(f"| {scene} | " + " | ".join(cells[kind] for kind in kinds) + " |")
  print("".join(f"\n{k}. {note[:500]}" for k, note in enumerate(notes, 1)))


def _table_time(rows: list[dict[str, object]]) -> None:
  """A line an edit: median and worst seconds from the save to the image, and the steps of the median one."""
  print("| Scene | Edit | Way | Median | Worst | Read | Build | Upload | Image | Undo | Compiled |\n" + "| --- " * 11 + "|")
  for row in rows:
    times = row.get("times")
    if not isinstance(times, list) or not times or "seconds" not in times[0]:
      continue
    ordered = sorted(times, key=lambda t: t["after"])
    middle = ordered[len(ordered) // 2]
    steps = " | ".join(f"{middle['seconds'].get(step, 0.0):.2f}" for step in ("read", "build", "upload", "image"))
    undo = row.get("undo")
    back = f"{np.median([t['after'] for t in undo]):.2f}" if isinstance(undo, list) and undo else ""
    count = sum(len(t.get("compiled", ())) for t in times)
    seconds = f"{middle['after']:.2f} | {ordered[-1]['after']:.2f}"
    print(f"| {row['scene']} | {row['kind']} | {middle['way']} | {seconds} | {steps} | {back} | {count} |")


def _table_endure(rows: list[dict[str, object]]) -> None:
  """A line a look at the memory."""
  print("| Scene | Edits | Host MB | GPU MB | Open files | Cache MB | Median s | Right |\n" + "| --- " * 8 + "|")
  for row in rows:
    if row["kind"] == "memory":
      print("| " + " | ".join(str(row[k]) for k in ("scene", "after", "host", "gpu", "files", "cache", "median", "ok")) + " |")
    elif row["kind"] == "fast edits":
      print(f"| {row['scene']} | 10 in 1 s | | | | | {row.get('after', '')} | {row['ok']} {row.get('error', '')} |")


_TABLES: dict[str, Callable[[list[dict[str, object]]], None]] = {
  "check": _table_check,
  "open": _table_check,
  "time": _table_time,
  "endure": _table_endure,
}


def main() -> int:
  """The command; 1 when something was wrong."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("command", choices=["check", "open", "time", "endure", "table"])
  parser.add_argument("list", type=Path)
  parser.add_argument("--work", type=lambda text: Path(text).absolute(), required=True)
  parser.add_argument("--scenes", nargs="*", default=[])
  parser.add_argument("--tier")
  parser.add_argument("--size", type=lambda text: tuple(int(n) for n in text.split("x")), default=(512, 512), help="WxH")
  parser.add_argument("--set", type=cli.setting, action="append", default=[], help="a raywarp setting: gi.enabled=false")
  parser.add_argument("--repeat", type=int, default=5)
  parser.add_argument("--kinds", help="of `time`: these edits only, comma separated")
  parser.add_argument("--count", type=int, default=200)
  args = parser.parse_args()
  if args.command == "table":
    table(args.work)
    return 0
  os.environ.setdefault("RAYWARP_CACHE_DIR", str(args.work / "cache"))
  benches = [Bench(entry, args, args.command) for entry in entries(args.list, args.scenes, args.tier)]
  if args.command == "open":
    opened(benches)
    return int(any(bench.wrong for bench in benches))
  for bench in benches:
    try:
      {"check": check, "time": measure, "endure": endure}[args.command](bench)
    except Exception as error:  # noqa: BLE001  # one scene's failure is a result
      bench.row(kind="scene", ok=False, error=f"{type(error).__name__}: {error}"[-900:])
      traceback.print_exc()
  return int(any(bench.wrong for bench in benches))


if __name__ == "__main__":
  sys.exit(main())
