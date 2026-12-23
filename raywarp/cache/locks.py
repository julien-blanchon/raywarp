"""File locks between processes."""

from __future__ import annotations

import contextlib
import errno
import os
import sys
from collections.abc import Generator
from pathlib import Path

if sys.platform == "win32":
  import msvcrt
else:
  import fcntl


@contextlib.contextmanager
def locked(path: Path) -> Generator[None]:
  """Holds an exclusive lock on file `path` (created) for the block; other processes wait."""
  path.parent.mkdir(parents=True, exist_ok=True)
  with path.open("a+b") as file:
    _lock(file.fileno())
    try:
      yield
    finally:
      _unlock(file.fileno())


def _lock(fd: int) -> None:
  if sys.platform == "win32":
    while True:
      os.lseek(fd, 0, os.SEEK_SET)
      try:
        msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
      except OSError as error:
        if error.errno != errno.EDEADLK:  # Windows gives up after 10 s: wait again
          raise
      else:
        return
  fcntl.flock(fd, fcntl.LOCK_EX)


def _unlock(fd: int) -> None:
  if sys.platform == "win32":
    os.lseek(fd, 0, os.SEEK_SET)
    msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
  else:
    fcntl.flock(fd, fcntl.LOCK_UN)
