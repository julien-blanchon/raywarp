"""Options of the golden image tests."""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
  import pytest


def pytest_addoption(parser: pytest.Parser) -> None:
  parser.addoption("--update-golden", action="store_true", help="write the golden references instead of comparing")
  parser.addoption("--golden-device", default="cpu", help="device that renders the golden scenes")
  parser.addoption("--golden-traversal", default="software", help='"software" or "optix"')
  parser.addoption("--golden-out", default=None, help="folder for the rendered images")
