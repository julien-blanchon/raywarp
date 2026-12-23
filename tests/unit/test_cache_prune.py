"""`raywarp.cache.prune`: the caches bounded by deleting their least recently used entries."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path
from typing import Final

import pytest

from raywarp.cache import prune
from raywarp.scene.build import cached
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model import rayw
from raywarp.scene.model.scene import Scene

# A process that maps the `.rayw` file it is given until its input ends.
HOLD: Final = (
  "import sys; from raywarp.scene.model import rayw; a = rayw.load(sys.argv[1]); print('mapped', flush=True); sys.stdin.read()"
)


def _file(path: Path, size: int, used: float) -> Path:
  """A cache file of `size` bytes last used at `used`."""
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_bytes(b"x" * size)
  os.utime(path, (used, used))
  return path


def _scene() -> SceneBuilder:
  """A builder of one triangle."""
  b = SceneBuilder()
  b.add_instance("mesh", mesh=b.add_mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0]], [[0, 1, 2]]))
  return b


def test_the_least_recently_used_entries_go_first(tmp_path: Path) -> None:
  """Oldest first until the caches fit; compiled kernels, locks and unknown files stay."""
  old_bake = _file(tmp_path / "bakes" / "gi" / "a.npz", 100, 1000.0)
  texture = _file(tmp_path / "textures" / "t.npy", 100, 2000.0)
  scene = _file(tmp_path / "office-1.rayw", 100, 4000.0)
  kept = [
    _file(tmp_path / "optix" / "optix7cache.db", 1000, 1.0),
    _file(tmp_path / "kernels" / "sm120" / "d0" / "files.json", 1000, 1.0),
    _file(tmp_path / "ptx" / "k.ptx", 1000, 1.0),
    _file(tmp_path / "textures" / "t.lock", 0, 1.0),
    _file(tmp_path / "hf" / "state.json", 1000, 1.0),
  ]
  done = prune.prune(250, tmp_path)
  assert (done.removed, done.freed, done.kept) == (1, 100, 200)
  assert not old_bake.exists() and texture.exists() and scene.exists()
  assert prune.prune(0, tmp_path).removed == 2
  assert not texture.exists() and not scene.exists() and all(p.exists() for p in kept)


def test_a_write_prunes_and_a_scene_in_use_stays(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Writing a scene prunes the older ones, except those mapped by a running process (this one, or
  another); a scene that is found prunes nothing."""
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path))
  monkeypatch.setattr(prune, "MAX_BYTES", 0)

  def load(name: str) -> Scene:
    key = rayw.CacheKey(adapter="test", source=str(tmp_path / name), options={}, code="code")
    return cached.load(key, tmp_path, _scene)

  def names() -> set[str]:
    return {p.name.partition("-")[0] for p in tmp_path.glob("*.rayw")}

  first = load("first")
  other = subprocess.Popen(
    [sys.executable, "-c", HOLD, str(next(tmp_path.glob("first-*.rayw")))], stdin=subprocess.PIPE, stdout=subprocess.PIPE
  )
  assert other.stdout is not None and other.stdout.readline() == b"mapped\n"
  del first
  second = load("second")
  assert names() == {"first", "second"}
  other.communicate()  # it ends
  found = load("second")
  assert names() == {"first", "second"}
  third = load("third")
  assert names() == {"second", "third"}
  assert len(second.instances) == len(found.instances) == len(third.instances) == 1


def test_caching_off_or_a_negative_size_raises(monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setenv("RAYWARP_CACHE_DIR", "")
  with pytest.raises(ValueError, match="caching is off"):
    prune.prune(0)
  with pytest.raises(ValueError, match=">= 0"):
    prune.prune(-1, Path("."))
