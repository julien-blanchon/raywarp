"""The creation of OptiX modules, OptiX faked."""

from __future__ import annotations

import dataclasses
import threading
import time
import types
from pathlib import Path

import pytest

from raywarp._base import threads
from raywarp.core.trace.optix import context, modules
from raywarp.core.trace.optix.pipeline import ModuleRecord

_PTX = b"// ptx\n.entry e()\n{\n}\n"


def _record(registers: int) -> ModuleRecord:
  """The compile options of a raygen with constants."""
  return ModuleRecord(registers, ((8, "00000000"),))


@dataclasses.dataclass
class FakeContext:
  """An OptiX context whose module compiles take `seconds`, recording each `(PTX, registers)` and
  the most compiles at once."""

  seconds: float = 0.0
  made: list[tuple[bytes, int]] = dataclasses.field(default_factory=list)
  running: int = 0
  most: int = 0
  lock: threading.Lock = dataclasses.field(default_factory=threading.Lock)

  def module(self, mco: object, _pco: object, ptx: bytes) -> types.SimpleNamespace:
    with self.lock:
      self.running += 1
      self.most = max(self.most, self.running)
    time.sleep(self.seconds)
    with self.lock:
      self.running -= 1
      self.made.append((ptx, mco.maxRegisterCount))  # pyrefly: ignore[missing-attribute]
    return types.SimpleNamespace(destroy=lambda: None)


@pytest.fixture
def user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
  """Isolated local raywarp cache directory."""
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "user"))
  return tmp_path / "user"


def test_a_module_is_created_once_at_a_time_across_threads(user: Path) -> None:
  """Threads needing the same module wait for one creation (OptiX's disk cache then serves the
  others), a lock file per module in raywarp's cache; other modules create in parallel."""
  ctx = FakeContext(seconds=0.2)
  same = [threading.Thread(target=modules.create, args=(ctx, _PTX, _record(96))) for _ in range(3)]
  for t in same:
    t.start()
  for t in same:
    t.join()
  assert ctx.most == 1 and ctx.made == [(_PTX, 96)] * 3
  assert len(list((user / "optix" / "locks").glob("*.lock"))) == 1
  ctx = FakeContext(seconds=0.2)
  other = [threading.Thread(target=modules.create, args=(ctx, _PTX, _record(r))) for r in (96, 128)]
  for t in other:
    t.start()
  for t in other:
    t.join()
  assert ctx.most == 2


def test_a_failed_creation_says_so() -> None:
  """OptiX rejecting a module raises with its cause."""

  class Rejecting:
    def module(self, *_args: object) -> object:
      raise ValueError("bad PTX")

  with pytest.raises(RuntimeError, match="could not create the program module: bad PTX"):
    modules.create(Rejecting(), _PTX, _record(96))  # pyrefly: ignore[bad-argument-type]


def test_an_optix_compile_leaves_few_threads_on_a_machine_of_many_cores(monkeypatch: pytest.MonkeyPatch) -> None:
  """The threads stay for the process's life, and containers limit how many there are."""
  monkeypatch.setattr(threads, "process_cores", lambda: 192)

  def execute(task: int, _room: int) -> list[int]:
    time.sleep(0.01)
    return list(range(2, 202)) if task == 1 else []

  monkeypatch.setattr(context, "_execute", execute)
  context._task_pool.cache_clear()
  assert context._run_tasks(1) == 201
  assert sum(t.name.startswith("rw_optix_task") for t in threading.enumerate()) <= 32
  context._task_pool.cache_clear()
