"""The optional packages (the extras of `pip install raywarp[...]`)."""

from __future__ import annotations

import importlib


class MissingExtraError(ModuleNotFoundError):
  """An optional package that is not installed; the message has the command that installs it."""


def require_extra(package: str, *, extra: str) -> None:
  """Imports `package`, which `extra` installs.

  Raises:
    MissingExtraError: when it is not installed (what it needs itself raises as Python does).
  """
  try:
    importlib.import_module(package)
  except ModuleNotFoundError as error:
    if error.name != package:
      raise
    message = f'{package} is not installed: pip install "raywarp[{extra}]"'
    raise MissingExtraError(message, name=package) from None
