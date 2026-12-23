"""How every renderer is measured: the same warm-up, timing, memory sampling and result row.

A renderer file defines `MODES` and `load(job) -> Loaded` and ends with `measure.main(MODES, load)`.
Standard library and NumPy only, because it runs inside every renderer's own environment."""

from __future__ import annotations

import argparse
import ctypes
import dataclasses
import importlib.metadata
import json
import signal
import statistics
import struct
import threading
import time
import zlib
from collections.abc import Callable
from pathlib import Path

import numpy as np

from benchmarks import scene as scenes

WARMUP_FRAMES = 40  # temporal renderers need this many to settle; everyone gets them
INTERVALS = 3
TIME_LIMIT_S = 900  # for the whole process, loading and compiling included
INTERVAL_S = 1.0
# An image whose values vary less than this (of 255) shows nothing.
BLANK_STD = 2.0


def size(text: str) -> tuple[int, int]:
  """ "512" (square) or "1920x1080"."""
  width, _, height = text.partition("x")
  return int(width), int(height or width)


@dataclasses.dataclass(frozen=True)
class Job:
  """One measurement: `worlds` images of `width` x `height`, one camera per world (`views`)."""

  scene: scenes.Scene
  mode: str
  worlds: int
  width: int
  height: int
  out: Path

  @property
  def views(self) -> list[scenes.View]:
    return self.scene.views(self.worlds)

  def file(self, kind: str) -> Path:
    """The scene in format `kind`; its smaller version `<kind>_batch`, if it has one, for more than
    one world."""
    batch = f"{kind}_batch"
    return self.scene.file(batch if self.worlds > 1 and batch in self.scene.files else kind)


@dataclasses.dataclass(frozen=True)
class Loaded:
  """A renderer ready to draw.

  Attributes:
    render: draws every world; the images stay on the GPU.
    sync: waits until the GPU is done.
    image: world 0 as (height, width, 3) uint8.
    versions: the packages whose versions the row records.
  """

  render: Callable[[], object]
  sync: Callable[[], object]
  image: Callable[[], np.ndarray]
  versions: tuple[str, ...]


class DeviceMemory:
  """Peak memory of GPU 0 over all processes (NVML), sampled every 5 ms from construction."""

  class _Info(ctypes.Structure):
    _fields_ = (("total", ctypes.c_ulonglong), ("free", ctypes.c_ulonglong), ("used", ctypes.c_ulonglong))

  def __init__(self) -> None:
    self._nvml = ctypes.CDLL("libnvidia-ml.so.1")
    self._device = ctypes.c_void_p()
    if self._nvml.nvmlInit_v2() or self._nvml.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(self._device)):
      raise RuntimeError("NVML does not see a GPU")
    self.idle_mb = self.peak_mb = self._used_mb()
    threading.Thread(target=self._sample, daemon=True).start()

  def _info(self) -> _Info:
    info = self._Info()
    self._nvml.nvmlDeviceGetMemoryInfo(self._device, ctypes.byref(info))
    return info

  def _used_mb(self) -> float:
    return self._info().used / 2**20

  def free_mb(self) -> float:
    return self._info().free / 2**20

  def restart(self) -> float:
    """Forgets the peak; returns the memory in use now."""
    self.peak_mb = self._used_mb()
    return self.peak_mb

  def _sample(self) -> None:
    while True:
      self.peak_mb = max(self.peak_mb, self._used_mb())
      time.sleep(0.005)


def frame_times(loaded: Loaded, warmup: int = WARMUP_FRAMES, interval_s: float = INTERVAL_S) -> list[float]:
  """Milliseconds per frame of each interval, after the warm-up. One frame draws every world."""

  def seconds(frames: int) -> float:
    start = time.perf_counter()
    for _ in range(frames):
      loaded.render()
    loaded.sync()
    return time.perf_counter() - start

  seconds(warmup)
  frames = max(3, round(interval_s * 5 / seconds(5)))
  return [seconds(frames) / frames * 1e3 for _ in range(INTERVALS)]


def measure(job: Job, load: Callable[[Job], Loaded], started: float) -> dict[str, object]:
  """The measured part of a row."""
  memory = DeviceMemory()
  loaded = load(job)
  loaded.render()
  loaded.sync()
  first_frame_s = time.time() - started
  intervals = frame_times(loaded)
  ms = statistics.median(intervals)
  peak_mb = memory.peak_mb - memory.idle_mb
  image = loaded.image()
  if image.shape != (job.height, job.width, 3) or image.dtype != np.uint8:
    raise ValueError(f"image is {image.shape} {image.dtype}, asked for {(job.height, job.width, 3)} uint8")
  write_png(job.out, image)
  if image.std() < BLANK_STD:
    raise ValueError("the image is blank")
  return {
    "ms": round(ms, 4),
    "images_per_s": round(job.worlds * 1e3 / ms, 1),
    "intervals_ms": [round(v, 4) for v in intervals],
    "memory_mb": round(peak_mb),
    "idle_mb": round(memory.idle_mb),
    "first_frame_s": round(first_frame_s, 2),
    "versions": {name: importlib.metadata.version(name) for name in loaded.versions},
  }


def write_png(path: Path, rgb: np.ndarray) -> None:
  """Saves (H, W, 3) uint8 `rgb`."""

  def chunk(kind: bytes, data: bytes) -> bytes:
    return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

  height, width, _ = rgb.shape
  rows = b"".join(b"\0" + row.tobytes() for row in np.ascontiguousarray(rgb))
  header = struct.pack(">IIBBBBB", width, height, 8, 2, 0, 0, 0)
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows, 6)) + chunk(b"IEND", b""))


def main(modes: dict[str, str], load: Callable[[Job], Loaded]) -> None:
  """The command line of a renderer file, called by `python -m benchmarks run`. Prints the row,
  which starts with its "work"; an exception ends the process and `run` records it."""
  p = argparse.ArgumentParser()
  p.add_argument("--scene", required=True)
  p.add_argument("--mode", required=True, choices=list(modes))
  p.add_argument("--worlds", type=int, required=True)
  p.add_argument("--width", type=int, required=True)
  p.add_argument("--height", type=int, required=True)
  p.add_argument("--image", type=Path, required=True)
  p.add_argument("--started", type=float, required=True, help="when `run` started this process [Unix s]")
  a = p.parse_args()
  signal.alarm(TIME_LIMIT_S)
  job = Job(scenes.load(a.scene), a.mode, a.worlds, a.width, a.height, a.image)
  print(json.dumps({"work": modes[a.mode]} | measure(job, load, a.started)), flush=True)
