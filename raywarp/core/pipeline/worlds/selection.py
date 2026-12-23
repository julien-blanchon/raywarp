"""`WorldSelection`: the worlds a caller names (`Renderer.reset_worlds`) as a device mask."""

from __future__ import annotations

from collections.abc import Sequence
from typing import cast, final

import numpy as np
import warp as wp

from raywarp.core.post.temporal.history import scatter_world_ids

type WorldMask = wp.array[bool, [int]]
# A mask or ids: on the device (read by the kernels only, no host read), or on the host.
type Worlds = (
  WorldMask
  | wp.array[wp.int32, [int]]
  | wp.array[wp.int64, [int]]
  | np.ndarray[tuple[int], np.dtype[np.bool_ | np.integer]]
  | Sequence[int]
)


@final
class WorldSelection:
  """Turns world masks and ids into the (nworld,) device mask the reset kernels read."""

  def __init__(self, nworld: int, device: wp.Device) -> None:
    """The selections of `nworld` worlds."""
    self._nworld = nworld
    self._device = device
    self._mask: WorldMask | None = None  # written again by every selection but a device mask

  def mask(self, worlds: Worlds) -> WorldMask | None:
    """The mask of `worlds`; None: they name no world.

    Raises:
      TypeError: for something else than a mask or integer ids.
      ValueError: for another shape, dtype or device, or an id out of [0, nworld) (ids on the
        device are not read back: the kernel leaves those out).
    """
    if isinstance(worlds, wp.array):
      return self._of_device(worlds)
    if isinstance(worlds, (str, bytes)) or not isinstance(worlds, (np.ndarray, Sequence)):
      raise TypeError(f"reset_worlds(worlds): expected a mask or integer world ids, got {type(worlds).__name__}")
    chosen = self._of_host(worlds)
    if not chosen.any():
      return None
    mask = self._own_mask()
    mask.assign(chosen)
    return mask

  def _own_mask(self) -> WorldMask:
    """The mask this object writes."""
    if self._mask is None:
      self._mask = wp.zeros(self._nworld, dtype=bool, device=self._device)
    return self._mask

  def _of_device(self, worlds: wp.array) -> WorldMask | None:
    """`mask` of a device array: itself, or its ids scattered into the own mask."""
    if wp.get_device(worlds.device) != self._device:
      raise ValueError(f"reset_worlds(worlds): array must be on {self._device}, got {worlds.device}")
    if not worlds.is_contiguous:
      raise ValueError("reset_worlds(worlds): Warp array must be contiguous")
    if worlds.dtype == wp.bool and worlds.shape == (self._nworld,):
      return cast("WorldMask", worlds)
    if worlds.dtype not in (wp.int32, wp.int64) or worlds.ndim != 1:
      raise ValueError(
        f"reset_worlds(worlds): expected a bool ({self._nworld},) mask or (k,) int32 / int64 ids, "
        f"got {wp.types.type_repr(worlds.dtype)} {worlds.shape}"
      )
    if not worlds.shape[0]:
      return None
    mask = self._own_mask()
    scatter_world_ids(cast("wp.array[wp.int32, [int]] | wp.array[wp.int64, [int]]", worlds), mask)
    return mask

  def _of_host(self, worlds: np.ndarray | Sequence[int]) -> np.ndarray[tuple[int], np.dtype[np.bool_]]:
    """The host mask of a host mask or of host ids."""
    if not isinstance(worlds, np.ndarray):
      if any(isinstance(w, bool) or not isinstance(w, (int, np.integer)) for w in worlds):
        raise TypeError("reset_worlds(worlds): a sequence must hold integer world ids")
      worlds = np.array(worlds, dtype=np.int64)
    if worlds.dtype == np.bool_:
      if worlds.shape != (self._nworld,):
        raise ValueError(f"reset_worlds(worlds): a bool mask must have shape ({self._nworld},), got {worlds.shape}")
      return worlds
    if not np.issubdtype(worlds.dtype, np.integer) or worlds.ndim != 1:
      raise ValueError(f"reset_worlds(worlds): expected (k,) integer ids, got {worlds.dtype} {worlds.shape}")
    if worlds.size and (worlds.min() < 0 or worlds.max() >= self._nworld):
      raise ValueError(f"reset_worlds(worlds): world ids must be in [0, {self._nworld})")
    chosen = np.zeros(self._nworld, dtype=np.bool_)
    chosen[worlds] = True
    return chosen
