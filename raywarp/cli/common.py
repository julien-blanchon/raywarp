"""What the `raywarp` subcommands share: the subparsers type, a WIDTHxHEIGHT option, the
settings, the import of the renderer."""

from __future__ import annotations

import argparse
import gc

from raywarp.settings import PRESETS, RenderSettings

type Sub = argparse._SubParsersAction[argparse.ArgumentParser]


def size(text: str) -> tuple[int, int]:
  """A "WIDTHxHEIGHT" command-line value (positive integers).

  Raises:
    argparse.ArgumentTypeError: for another text.
  """
  try:
    width, height = (int(v) for v in text.lower().split("x"))
  except ValueError:
    raise argparse.ArgumentTypeError(f"size {text!r}: expected WIDTHxHEIGHT, e.g. 1024x576") from None
  if width < 1 or height < 1:
    raise argparse.ArgumentTypeError(f"size {text!r}: width and height must be positive")
  return width, height


def settings(name: str) -> RenderSettings:
  """The settings of the preset `name` (`--settings`)."""
  return RenderSettings().replace(PRESETS[name])


def check_device(device: str) -> None:
  """Checks that `device` (`--device`) can be used, before anything is loaded onto it.

  Raises:
    SystemExit: for a CUDA device on a machine without one.
  """
  import warp as wp  # noqa: PLC0415  # after the command line (fast --help)

  if device.startswith("cuda") and not wp.get_cuda_device_count():
    raise SystemExit(f"device {device!r} requested, but no CUDA GPU is available (use --device cpu)")


def import_renderer() -> None:
  """Imports the renderer and the USD reader; for programs that own their process."""
  import raywarp as rw  # noqa: PLC0415

  # The import makes 500,000 objects that stay (Warp parses each kernel). Python's garbage collector
  # would scan them again and again: 0.3 s of 2.6. Frozen, it leaves them out for good.
  gc.disable()
  try:
    import raywarp.formats.usd  # noqa: PLC0415

    _ = rw.Renderer
    gc.freeze()
  finally:
    gc.enable()
