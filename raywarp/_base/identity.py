"""`Same`: an object as a part of a cache key; `same_memory`: whether two arrays are one."""

from __future__ import annotations

import dataclasses
from typing import TYPE_CHECKING, final

if TYPE_CHECKING:
  from raywarp._base.dims import AnyDeviceArray


@final
@dataclasses.dataclass(frozen=True, eq=False, slots=True)
class Same:
  """An object in a cache key, equal to itself only. The key holds it: Python gives the `id()` of a
  freed object to the next one, so a key of bare ids can match an object it never saw."""

  obj: object

  def __eq__(self, other: object) -> bool:
    """Whether `other` holds the same object."""
    return isinstance(other, Same) and self.obj is other.obj

  def __hash__(self) -> int:
    """The held object's id."""
    return id(self.obj)


def same_memory(a: AnyDeviceArray, b: AnyDeviceArray) -> bool:
  """Whether `a` and `b` are the same array, or two views of the same elements. Only while both
  live: a freed array's address can be another's."""
  return a is b or (a.device == b.device and (a.ptr, a.dtype, a.shape, a.strides) == (b.ptr, b.dtype, b.shape, b.strides))
