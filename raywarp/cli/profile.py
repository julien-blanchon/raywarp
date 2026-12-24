"""`raywarp profile SCENE`: where a frame's time and the renderer's memory go."""

from __future__ import annotations

import argparse
from pathlib import Path

from raywarp.cli.common import Sub, settings, size
from raywarp.settings import PRESETS


def register(sub: Sub) -> None:
  """Adds `profile`."""
  p = sub.add_parser("profile", help="time each stage of a frame and list the memory by owner", description=__doc__)
  p.add_argument("scene", type=Path, help="a scene file (.rayw, USD, glTF, or MJCF)")
  p.add_argument("--settings", choices=list(PRESETS), default="balanced", help="the preset (default: balanced)")
  p.add_argument("--size", type=size, default=(512, 512), help="WIDTHxHEIGHT (default: 512x512)")
  p.add_argument("--worlds", type=int, default=1, help="worlds rendered per frame (default: 1)")
  p.add_argument("--device", default="cuda", help="Warp device (default: cuda)")
  p.add_argument("--warmup", type=int, default=1, help="frames before timing (default: 1)")
  p.add_argument("--repeats", type=int, default=3, help="measured frames averaged (default: 3)")
  p.add_argument("--features", action="store_true", help="also what each feature costs and the setting that turns it off")
  p.add_argument("--json", type=Path, default=None, help="also write the values to this JSON file")
  p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
  """Profiles the scene and prints the table."""
  import numpy as np  # noqa: PLC0415
  import warp as wp  # noqa: PLC0415

  import raywarp as rw  # noqa: PLC0415
  from raywarp.viewer.camera import view_camera  # noqa: PLC0415
  from raywarp.viewer.scenes import file_entry, load  # noqa: PLC0415

  with wp.ScopedDevice(args.device):
    loaded = load(file_entry(args.scene), args.device, nworld=args.worlds)
    pose = view_camera(loaded.view).pose()
    camera = rw.CameraSpec(fovy=loaded.view[2])
    with rw.Renderer(
      loaded.gpu, nworld=args.worlds, cameras=[camera], resolution=args.size, settings=settings(args.settings)
    ) as r:
      r.camera_pose.assign(np.tile(pose, (args.worlds, 1, 1)))
      profile = r.profile(loaded.sim, warmup=args.warmup, repeats=args.repeats, features=args.features)
  if args.json is not None:
    profile.write_json(args.json)
  print(profile)
  return 0
