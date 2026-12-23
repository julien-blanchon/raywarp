"""What the `raywarp` subcommands share: the subparsers type, a WIDTHxHEIGHT option, the
settings."""

from __future__ import annotations

import argparse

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
