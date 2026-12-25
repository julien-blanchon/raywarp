"""The process that holds the scene: it answers one JSON line with one JSON line on a Unix socket."""

from __future__ import annotations

import ctypes
import dataclasses
import gc
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import final

from raywarp_live.session import Look, Session, View

# Seconds between two looks at the scene's files.
POLL = 0.1


def _look(look: Look, request: dict[str, object]) -> Look:
  """`look` with the `camera`, `size` and `set` of a request."""
  changes: dict[str, object] = {}
  match request.get("camera"):
    case str(name):
      changes["camera"] = name
    case [list(eye), list(target), float(fovy)]:
      changes["camera"] = View((eye[0], eye[1], eye[2]), (target[0], target[1], target[2]), fovy)
  match request.get("size"):
    case [int(width), int(height)]:
      changes["size"] = (width, height)
  match request.get("set"):
    case dict(settings):
      changes["settings"] = {**look.settings, **settings}
  return dataclasses.replace(look, **changes)  # pyrefly: ignore[bad-argument-type]  # checked above


def _give_back() -> None:
  """Returns the memory of the scene before to the system: else each edit adds some for a long time."""
  gc.collect()
  if sys.platform == "linux":
    ctypes.CDLL(None).malloc_trim(0)


@final
class Server:
  """A session and the image file it keeps up to date."""

  def __init__(self, session: Session, out: str) -> None:
    """Serves `session`, whose images go to `out`."""
    self.session, self.out = session, out
    self.running = True
    self.seen = session.files()  # as the last answer, good or bad, saw them

  def answer(self, request: dict[str, object]) -> dict[str, object]:
    """Does what `request` asks; an error leaves the last good scene and image in place."""
    if request.get("do") == "stop":
      self.running = False
      return {"ok": True}
    out = str(request.get("out") or self.out)
    self.seen = self.session.files()
    try:
      done = self.session.render(out, _look(self.session.look, request))
    except Exception as error:  # noqa: BLE001  # whatever is wrong with the file is the user's to read
      return {"ok": False, "error": f"{type(error).__name__}: {error}", "kept": self.session.image is not None}
    self.out = out
    if self.session.loaded is not None:
      self.seen = self.session.loaded.files  # an edit since they were read is still to come
    return {"ok": True, "image": out, **dataclasses.asdict(done)}

  def serve(self, address: Path, *, watch: bool) -> None:
    """Answers until a stop request; with `watch`, also renders when a file of the scene changed."""
    with socket.socket(socket.AF_UNIX) as listener:
      listener.bind(str(address))  # in a folder of the user alone
      listener.listen()
      listener.settimeout(POLL if watch else None)
      try:
        print(json.dumps({"ok": True, "socket": str(address), "pid": os.getpid()}), flush=True)
        while self.running:
          try:
            client, _ = listener.accept()
          except TimeoutError:
            now = self.session.files()
            time.sleep(POLL / 2)
            if now != self.seen and now == self.session.files():  # an edit, and its write is over
              print(json.dumps(self.answer({})), flush=True)
              _give_back()
            continue
          with client, client.makefile("rw") as lines:
            try:
              client.settimeout(10)
              reply = json.dumps(self.answer(json.loads(lines.readline())))
              print(reply, flush=True)
              lines.write(reply + "\n")
              lines.flush()
            except (OSError, ValueError) as error:  # the client left or sent no JSON: the scene stays
              print(f"client: {error}", file=sys.stderr, flush=True)
          _give_back()
      finally:
        address.unlink(missing_ok=True)


def run(address: Path, request: dict[str, object], *, scene: str, watch: bool, device: str | None) -> int:
  """Opens `scene`, renders it once as `request` says and serves; the exit code."""
  signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
  with Session(scene, device=device) as session:
    server = Server(session, str(request["out"]))
    first = server.answer(request)
    print(json.dumps(first), flush=True)
    if not first["ok"]:
      return 1
    server.serve(address, watch=watch)
  return 0
