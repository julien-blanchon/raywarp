"""`raywarp convert IN.gltf OUT.xml`: a glTF 2.0 asset (.gltf / .glb) to a visual-only MJCF model
(`raywarp.integrations.mujoco.from_gltf`, its meshes and textures beside it). Needs the
`mujoco` extra.
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from raywarp._base.extras import require_extra
from raywarp.cli.common import Sub


def register(sub: Sub) -> None:
  """Adds `convert`."""
  p = sub.add_parser("convert", help="convert a glTF asset to MJCF (.xml)", description=__doc__)
  p.add_argument("source", type=Path, help="the glTF asset (.gltf / .glb)")
  p.add_argument("out", type=Path, help="the output .xml (MJCF)")
  p.add_argument("--scale", type=float, default=1.0, help="scale the model (default: 1)")
  p.add_argument("--normalize", type=float, default=None, help="largest extent in metres, centred, resting on z = 0")
  p.set_defaults(run=run)


def run(args: argparse.Namespace) -> int:
  """Converts; prints what was written."""
  if args.source.suffix.lower() not in (".gltf", ".glb"):
    raise SystemExit(f"raywarp convert: {args.source}: not a glTF asset (.gltf / .glb)")
  if args.out.suffix.lower() != ".xml":
    raise SystemExit(f"raywarp convert: {args.out}: write .xml (MJCF); scenes load glTF directly")
  if not (math.isfinite(args.scale) and args.scale > 0.0):
    raise SystemExit(f"raywarp convert: --scale must be positive and finite, got {args.scale}")
  if args.normalize is not None and not (math.isfinite(args.normalize) and args.normalize > 0.0):
    raise SystemExit(f"raywarp convert: --normalize must be positive and finite, got {args.normalize}")
  require_extra("mujoco", extra="mujoco")
  from raywarp.integrations.mujoco import from_gltf as to_mjcf  # noqa: PLC0415  # the mujoco extra

  try:
    print(to_mjcf.convert(args.source, args.out.parent, args.out.stem, args.scale, args.normalize))
  except (OSError, ValueError) as error:  # a missing or damaged asset: the message names it
    raise SystemExit(f"raywarp convert: {error}") from error
  return 0
