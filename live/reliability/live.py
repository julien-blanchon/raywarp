"""`raywarp-live start SCENE --watch` as a user runs it, from outside."""

from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Self, final

import numpy as np
from PIL import Image

from raywarp_live import cli
from reliability.files import Camera

_COMMAND = [sys.executable, "-c", "from raywarp_live.cli import main; raise SystemExit(main())"]


class Dead(Exception):
  """The process that holds the scene ended or does not answer."""


@final
class Live:
  """A held scene. An answer is the JSON of a render and "after", the seconds from `since` to it."""

  def __init__(self, scene: Path, camera: Camera, more: list[str], out: Path, name: str, cache: Path | None) -> None:
    """Starts the process, with the options `more`; `first` is its first answer. `cache`: raywarp's (None: the shared one)."""
    self.out, self.name, self.wait = out, name, 600.0
    out.parent.mkdir(parents=True, exist_ok=True)
    self.log = out.with_suffix(".log").open("w")
    command = [
      *_COMMAND,
      "start",
      str(scene),
      "--watch",
      "--name",
      name,
      f"--camera={_camera(camera)}",
      "--out",
      str(out),
      *more,
    ]
    start = time.perf_counter()
    env = dict(os.environ) if cache is None else {**os.environ, "RAYWARP_CACHE_DIR": str(cache)}
    self.process = subprocess.Popen(command, stdout=subprocess.PIPE, stderr=self.log, text=True, env=env)
    self._lines: queue.Queue[tuple[float, str]] = queue.Queue()
    threading.Thread(target=self._listen, daemon=True).start()
    self.longest = 1.0  # seconds of an answer
    self.first = self.answer(start)
    if self.first["ok"]:
      self._line()  # it listens

  def _listen(self) -> None:
    """Keeps the time of each line."""
    assert self.process.stdout is not None
    for line in self.process.stdout:
      if line.startswith("{"):
        self._lines.put((time.perf_counter(), line))
    self._lines.put((time.perf_counter(), ""))

  def _line(self, wait: float | None = None) -> tuple[float, str]:
    """The next line; `queue.Empty` after `wait` seconds."""
    when, line = self._lines.get(timeout=self.wait if wait is None else wait)
    if not line:
      raise Dead(f"exit code {self.process.wait(10)}: {self.out.with_suffix('.log').read_text()[-600:]}")
    return when, line

  def answer(self, since: float, wait: float | None = None) -> dict[str, object]:
    """The next answer."""
    try:
      when, line = self._line(wait)
    except queue.Empty:
      raise Dead(f"no answer in {self.wait if wait is None else wait:.0f} s") from None
    return self._told(line, when - since)

  def _told(self, line: str, after: float) -> dict[str, object]:
    """The answer of a line."""
    answer: dict[str, object] = {**json.loads(line), "after": round(after, 3)}
    if isinstance(seconds := answer.get("seconds"), dict):
      self.longest = max(self.longest, seconds["total"])
    return answer

  def settled(self, since: float, last: dict[str, object] | None = None) -> dict[str, object]:
    """The last answer (after `last`): no other one comes for twice the longest time of one. An error has no time.

    The silence is counted in tenths of a second: a machine that stops all processes for a while adds one of them."""
    last = last or self.answer(since)
    quiet = 0.0
    while quiet < 0.5 + 2.0 * self.longest:
      try:
        when, line = self._line(0.1)
      except queue.Empty:
        quiet += 0.1
        continue
      last, quiet = self._told(line, when - since), 0.0
    return last

  def look(self, camera: Camera) -> dict[str, object]:
    """Asks for another camera, as `raywarp-live render --camera` does."""
    start = time.perf_counter()
    cli.send(self.name, {"do": "render", "camera": camera if isinstance(camera, str) else list(camera)})
    return self.answer(start)

  def image(self) -> np.ndarray:
    """The image file."""
    with Image.open(self.out) as image:
      return np.asarray(image)

  def memory(self) -> dict[str, float]:
    """Memory of the process and the GPU [MB] and its open files."""
    folder = Path(f"/proc/{self.process.pid}")
    rss = next(line for line in (folder / "status").read_text().splitlines() if line.startswith("VmRSS"))
    query = ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"]
    rows = [row.split(",") for row in subprocess.run(query, capture_output=True, text=True, check=True).stdout.splitlines()]
    gpu = sum(int(mb) for pid, mb in rows if int(pid) == self.process.pid)
    return {"host": int(rss.split()[1]) // 1024, "gpu": gpu, "files": len(os.listdir(folder / "fd"))}

  def __enter__(self) -> Self:
    """The held scene."""
    return self

  def __exit__(self, *_: object) -> None:
    """Ends the process."""
    if self.process.poll() is None:
      self.process.terminate()
      try:
        self.process.wait(30)
      except subprocess.TimeoutExpired:
        self.process.kill()
    self.log.close()


def _camera(camera: Camera) -> str:
  """The value of `--camera`."""
  if isinstance(camera, str):
    return camera
  eye, target, fovy = camera
  return f"{','.join(map(str, eye))}:{','.join(map(str, target))}:{fovy}"
