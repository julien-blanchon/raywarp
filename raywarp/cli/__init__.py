"""`raywarp`: the command line (the Python API first; this is a thin layer over it).

  raywarp view [SCENE ...]                the web viewer (`raywarp.viewer`)
  raywarp record SCENE OUT.mp4            an MP4 of a scene, the camera orbiting (`raywarp.video`)
  raywarp convert IN.gltf OUT.xml         glTF -> MJCF (`raywarp.integrations.mujoco.from_gltf`)
  raywarp prepare IN.usd [-o OUT.rayw]    a USD stage baked to a `.rayw` scene file
  raywarp warmup [--device D]             compile every program for this machine, once
  raywarp profile SCENE                   the time of each stage of a frame, the memory by owner
  raywarp cache info | prune --max-gb N   the disk caches (`raywarp.cache`)
  raywarp info                            the environment: GPU, driver, OptiX, Warp, caches

Each subcommand imports its adapters and extras when it runs.
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from raywarp._base.extras import MissingExtraError
from raywarp.cli import cache, convert, info, prepare, profile, record, view, warmup
from raywarp.cli.common import check_device, import_renderer

# The subcommands in `--help` order; each module's `register` adds its parser.
_COMMANDS = (view, record, convert, prepare, warmup, profile, cache, info)


def parser() -> argparse.ArgumentParser:
  """The `raywarp` parser: one subparser per command, its `run(args) -> int` as `run`."""
  p = argparse.ArgumentParser(prog="raywarp", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  sub = p.add_subparsers(dest="command", required=True, metavar="COMMAND")
  for command in _COMMANDS:
    command.register(sub)
  return p


def main(argv: Sequence[str] | None = None) -> int:
  """Runs the command line `argv` (default: the process's); its exit status."""
  args = parser().parse_args(argv)
  if args.command in ("view", "record", "profile"):
    check_device(args.device)
    import_renderer()
  try:
    return int(args.run(args))
  except MissingExtraError as error:
    raise SystemExit(f"raywarp {args.command}: {error}") from None
