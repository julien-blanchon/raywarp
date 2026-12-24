"""`_base.threads`: the process's worker threads."""

from __future__ import annotations

import signal
import sys
import threading
import time
from collections.abc import Callable

import pytest

from raywarp._base import threads


@pytest.mark.parametrize("cores", [1, 4])
def test_results_and_errors_are_those_of_a_loop(cores: int, monkeypatch: pytest.MonkeyPatch):
  """Results in order; the error of the first failing item, once no item runs any more."""
  monkeypatch.setattr(threads, "process_cores", lambda: cores)
  assert threads.parallel_map(lambda x: x * x, range(100)) == [x * x for x in range(100)]
  assert threads.parallel_map(str, []) == []
  running: set[int] = set()

  def fail_late(x: int) -> None:
    """Item 2 fails after item 3 did."""
    running.add(x)
    time.sleep(0.05 if x == 2 else 0.0)
    running.remove(x)
    if x >= 2:
      raise ValueError(x)

  with pytest.raises(ValueError, match="2"):
    threads.parallel_map(fail_late, range(8))
  assert not running


def test_a_call_from_a_worker_runs_in_place():
  """Nested calls finish (a worker does not wait for the threads it and its like occupy)."""

  def inner(_: int) -> set[int]:
    """The threads a nested call used."""
    return set(threads.parallel_map(lambda _: threading.get_ident(), range(20)))

  assert all(len(used) == 1 for used in threads.parallel_map(inner, range(64)))


def test_threads_bounds_the_items_at_once():
  """`threads` = 1 runs in the caller's thread."""
  assert set(threads.parallel_map(lambda _: threading.get_ident(), range(20), 1)) == {threading.get_ident()}


def test_waiting_items_overlap_and_quick_ones_start_no_thread():
  """32 waits of 50 ms take far less than one after the other; items that end at once stay in the
  caller's thread."""
  start = time.perf_counter()
  used = threads.waiting_map(lambda _: (time.sleep(0.05), threading.get_ident())[1], range(32), 32)
  assert time.perf_counter() - start < 0.8  # 1.6 s in turn
  assert len(set(used)) > 8
  assert threads.waiting_map(lambda x: 2 * x, range(5), 32) == [0, 2, 4, 6, 8]
  assert set(threads.waiting_map(lambda _: threading.get_ident(), range(5), 32)) == {threading.get_ident()}


@pytest.mark.skipif(sys.platform == "win32", reason="no pthread_kill")
@pytest.mark.parametrize("run", [threads.parallel_map, lambda fn, items: threads.waiting_map(fn, items, 4)])
def test_no_item_runs_after_an_interrupt(
  run: Callable[[Callable[[int], None], range], object], monkeypatch: pytest.MonkeyPatch
):
  """Ctrl-C while the caller waits: the started items end, no other starts, then it is raised."""
  monkeypatch.setattr(threads, "process_cores", lambda: 4)
  main = threading.main_thread().ident
  assert main is not None
  started: list[int] = []
  ended: list[int] = []

  def work(i: int) -> None:
    """An item that writes the caller's arrays; one of them presses Ctrl-C."""
    started.append(i)
    time.sleep(0.05)
    if i == 5:
      signal.pthread_kill(main, signal.SIGINT)
    time.sleep(0.05)
    ended.append(i)

  with pytest.raises(KeyboardInterrupt):
    run(work, range(60))
  at_raise = len(ended)
  assert len(started) == at_raise < 20
  time.sleep(0.2)
  assert len(ended) == at_raise
