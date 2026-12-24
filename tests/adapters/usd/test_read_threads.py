"""USD's own threads during a read."""

import subprocess
import sys

_SCRIPT = """
from pxr import Usd, UsdGeom, Work
stage = Usd.Stage.CreateInMemory()
UsdGeom.Cube.Define(stage, "/cube")
Usd.Stage.Open(stage.GetRootLayer())  # USD's threads have started
from raywarp.formats.usd import util
util.READ_THREADS = 1
from raywarp.formats.usd.stage.reader import StageReader
read, seen = StageReader.read, []
StageReader.read = lambda self: (seen.append(Work.GetConcurrencyLimit()), read(self))
import raywarp.formats.usd
before = Work.GetConcurrencyLimit()
assert raywarp.formats.usd.read(stage).ninstance == 1
assert seen == [1] and Work.GetConcurrencyLimit() == before
"""


def test_the_read_of_an_open_stage_uses_few_threads_of_usd() -> None:
  """USD ignores a limit set in the thread that opened the stage: on 192 cores the read of one took
  7 times longer than of a file."""
  done = subprocess.run([sys.executable, "-c", _SCRIPT], capture_output=True, text=True, check=False, timeout=120)
  assert done.returncode == 0, done.stderr[-2000:]
