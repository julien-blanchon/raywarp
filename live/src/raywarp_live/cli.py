"""`raywarp-live`: `start` holds a scene in this process; `render` and `stop` talk to it. Only `start`
imports raywarp: the others take the start time of Python."""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import socket
import sys
from pathlib import Path

# glibc's M_ARENA_MAX: it keeps freed memory once per arena, and has eight arenas a core.
_ARENA_MAX = -8


def address(name: str) -> Path:
  """The socket of the held scene `name`, in a folder only this user can open."""
  folder = Path(os.environ.get("XDG_RUNTIME_DIR") or Path.home() / ".cache") / "raywarp-live"
  folder.mkdir(mode=0o700, parents=True, exist_ok=True)
  if folder.stat().st_uid != os.getuid() or folder.stat().st_mode & 0o077:
    raise ValueError(f"{folder} is open to other users")
  return folder / f"{name}.sock"


def send(name: str, request: dict[str, object]) -> dict[str, object]:
  """The answer of the process that holds scene `name`.

  Raises:
    ConnectionError: when no process holds it, or it ended meanwhile.
  """
  with socket.socket(socket.AF_UNIX) as s:
    try:
      s.connect(str(address(name)))
    except (FileNotFoundError, ConnectionRefusedError):
      raise ConnectionError(f"no scene is held as {name!r}: raywarp-live start SCENE") from None
    with s.makefile("rw") as lines:
      lines.write(json.dumps(request) + "\n")
      lines.flush()
      line = lines.readline()
  if not line:
    raise ConnectionError("the process that held the scene ended")
  return json.loads(line)


def _camera(text: str) -> str | list[object]:
  """A camera's name, or its [eye, target, fovy]."""
  if ":" not in text:
    return text
  eye, target, *fovy = text.split(":")
  points = [[float(x) for x in p.split(",")] for p in (eye, target)]
  if any(len(p) != 3 for p in points) or len(fovy) > 1:
    raise ValueError(text)
  return [*points, float(fovy[0]) if fovy else 45.0]


def setting(text: str) -> tuple[str, object]:
  """GROUP.FIELD and its value (JSON, else text)."""
  field, value = text.split("=", 1)
  try:
    return field, json.loads(value)
  except ValueError:
    return field, value


def _parser() -> argparse.ArgumentParser:
  """The command line."""
  look = argparse.ArgumentParser(add_help=False)
  look.add_argument("--name", default="main", help="one of several held scenes")
  look.add_argument("--out", type=lambda text: str(Path(text).absolute()), help="the image file (first: live.png)")
  look.add_argument("--size", type=lambda text: [int(n) for n in text.split("x")], help="WxH (first: 512x512)")
  look.add_argument(
    "--camera", type=_camera, help="a camera of the scene, or your own: --camera=X,Y,Z:X,Y,Z[:FOVY], eye and target"
  )
  look.add_argument("--set", type=setting, action="append", help="a raywarp setting: gi.enabled=false")
  parser = argparse.ArgumentParser(prog="raywarp-live", description=__doc__)
  commands = parser.add_subparsers(dest="do", required=True)
  start = commands.add_parser("start", parents=[look], help="hold a scene in this process")
  start.add_argument("scene", help="a .usd* or MJCF file")
  start.add_argument("--watch", action="store_true", help="render after every edit without being asked")
  start.add_argument("--device", help="a Warp device: cuda:0")
  commands.add_parser("render", parents=[look], help="render the files as they are now; options stay until changed")
  commands.add_parser("stop", parents=[look], help="end the process")
  return parser


def _start(place: Path, request: dict[str, object], args: argparse.Namespace) -> int:
  """Holds a scene in this process."""
  with socket.socket(socket.AF_UNIX) as s:
    if s.connect_ex(str(place)) == 0:
      raise ValueError(f"a scene is already held as {args.name!r}: stop it, or give another --name")
  place.unlink(missing_ok=True)  # left by a killed process
  if sys.platform == "linux":
    ctypes.CDLL(None).mallopt(_ARENA_MAX, 4)  # before any import starts a thread
  from raywarp.cli.common import import_renderer  # raywarp, for `start` only

  import_renderer()
  from raywarp_live import server

  request.setdefault("out", str(Path("live.png").absolute()))
  return server.run(place, request, scene=args.scene, watch=args.watch, device=args.device)


def main() -> int:
  """The command; its answers are JSON lines, its exit code 1 for an error."""
  args = _parser().parse_args()
  look = {"out": args.out, "size": args.size, "camera": args.camera, "set": args.set and dict(args.set)}
  request: dict[str, object] = {"do": args.do, **{key: value for key, value in look.items() if value is not None}}
  try:
    if args.do == "start":
      return _start(address(args.name), request, args)
    reply = send(args.name, request)
  except (ValueError, OSError) as error:
    print(f"raywarp-live: {error}", file=sys.stderr)
    return 1
  print(json.dumps(reply))
  return 0 if reply["ok"] else 1
