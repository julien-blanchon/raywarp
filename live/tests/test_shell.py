"""The held process, through the command."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest
from PIL import Image

from raywarp_live import server
from raywarp_live.session import Session
from tests.test_edits import LOOK, edit_walk

_COMMAND = [sys.executable, "-c", "from raywarp_live.cli import main; raise SystemExit(main())"]
_LOOK = ["--size", "48x32", "--camera", "0,-3,2:0,0,0.2:50", "--set", "gi.enabled=false"]


def _run(*args: str) -> tuple[int, dict]:
  done = subprocess.run([*_COMMAND, *args], stdout=subprocess.PIPE, text=True, timeout=120, check=False)
  return done.returncode, json.loads(done.stdout)


def test_the_client_imports_no_renderer():
  code = "import raywarp_live.cli, sys; print({'raywarp', 'warp', 'numpy'} & sys.modules.keys())"
  assert subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True).stdout == "set()\n"


@pytest.fixture
def held(tmp_path, monkeypatch):
  # a socket's path has 107 characters at most: relative to the folder both commands run in
  monkeypatch.chdir(tmp_path)
  monkeypatch.setenv("XDG_RUNTIME_DIR", ".")
  path = edit_walk.write(edit_walk.usd(edit_walk.World()), tmp_path / "scene")
  start = [*_COMMAND, "start", str(path), "--watch", "--out", str(tmp_path / "a.png"), *_LOOK]
  with subprocess.Popen(start, stdout=subprocess.PIPE, text=True) as process:
    assert process.stdout is not None
    lines = (json.loads(line) for line in process.stdout if line.startswith("{"))
    yield path, process, lines
    process.terminate()


def test_an_edit_saved_during_a_render_is_still_new(tmp_path, monkeypatch):
  world = edit_walk.World()
  path = edit_walk.write(edit_walk.usd(world), tmp_path)
  with Session(path, LOOK) as session:
    served = server.Server(session, str(tmp_path / "a.png"))
    render = session.render

    def slow(*args):
      done = render(*args)
      world.things["b"].pos = (0.5, 0.3, 0.2)
      edit_walk.write(edit_walk.usd(world), tmp_path)
      return done

    monkeypatch.setattr(session, "render", slow)
    assert served.answer({})["ok"]
    assert session.files() != served.seen


def test_an_edit_is_rendered_from_the_shell(held, tmp_path):
  path, process, lines = held
  assert next(lines)["way"] == "reload"
  socket = Path(next(lines)["socket"])
  assert socket.parent.stat().st_mode & 0o077 == 0
  world = edit_walk.World()
  world.things["b"].pos = (0.5, 0.3, 0.2)
  edit_walk.write(edit_walk.usd(world), path.parent)
  assert next(lines)["way"] == "moved"  # watched
  code, answer = _run("render", "--size", "64x32", "--out", str(tmp_path / "b.png"))
  assert (code, answer["way"], Image.open(tmp_path / "b.png").size) == (0, "look", (64, 32))
  path.write_text("not a stage")
  code, answer = _run("render")
  assert code == 1
  assert "scene.usda" in answer["error"]
  assert _run("stop")[0] == 0
  assert process.wait(30) == 0
  assert not socket.exists()
