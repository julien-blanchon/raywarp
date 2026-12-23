"""Atomic additions that also hold on the CPU, where a launch runs in bands on several threads and
Warp's own `wp.atomic_add` is a plain addition."""

from __future__ import annotations

import warp as wp


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  return wp::atomic_add(&values.data[index], 1);
  #elif defined(_MSC_VER)
  return _InterlockedExchangeAdd(reinterpret_cast<long volatile*>(&values.data[index]), 1);
  #else
  return __atomic_fetch_add(&values.data[index], 1, __ATOMIC_RELAXED);
  #endif
  """
)
def count_up(values: wp.array1d[wp.int32], index: int) -> int:
  """Adds one to `values[index]`; returns the value before."""
  ...


@wp.func_native(
  """
  #if defined(__CUDA_ARCH__)
  wp::atomic_add(&values.data[index], value);
  #else
  union { float f; int i; } seen, sum;
  #if defined(_MSC_VER)
  long volatile* at = reinterpret_cast<long volatile*>(&values.data[index]);
  long before = *at;
  do {
    seen.i = before;
    sum.f = seen.f + value;
    before = _InterlockedCompareExchange(at, sum.i, seen.i);
  } while (before != seen.i);
  #else
  int* at = reinterpret_cast<int*>(&values.data[index]);
  seen.i = __atomic_load_n(at, __ATOMIC_RELAXED);
  do {
    sum.f = seen.f + value;
  } while (!__atomic_compare_exchange_n(at, &seen.i, sum.i, true, __ATOMIC_RELAXED, __ATOMIC_RELAXED));
  #endif
  #endif
  """
)
def add(values: wp.array1d[wp.float32], index: int, value: float) -> None:
  """Adds `value` to `values[index]`."""
  ...
