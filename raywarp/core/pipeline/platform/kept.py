"""Assets kept from one upload to the next (`Kept`), found again by their content."""

from __future__ import annotations

from collections.abc import Callable
from typing import final


@final
class Kept[T]:
  """The assets of one kind the last upload used, by content key.

  An upload takes its assets from here (`get`, or `find` and `add`); `drop_unused` then forgets the
  others.
  """

  def __init__(self) -> None:
    """No assets."""
    self._assets: dict[str, T] = {}
    self._used: set[str] = set()

  def find(self, key: str) -> T | None:
    """The asset of `key`, or None."""
    asset = self._assets.get(key)
    if asset is not None:
      self._used.add(key)
    return asset

  def add(self, key: str, asset: T) -> T:
    """Keeps `asset` under `key`; returns it."""
    self._assets[key] = asset
    self._used.add(key)
    return asset

  def get(self, key: str, make: Callable[[], T]) -> T:
    """The asset of `key`, made and kept when there is none."""
    asset = self.find(key)
    return self.add(key, make()) if asset is None else asset

  def drop_unused(self) -> None:
    """Forgets the assets neither found nor added since the last call."""
    self._assets = {key: asset for key, asset in self._assets.items() if key in self._used}
    self._used = set()
