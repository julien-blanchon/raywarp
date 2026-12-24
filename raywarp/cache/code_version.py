"""Digests of source files: the part of a cache key that names the code which made the entry."""

from __future__ import annotations

import functools
import hashlib
import importlib
from collections.abc import Iterable
from pathlib import Path
from typing import Final

# The files of a package `code_version` reads: its Python and C++ sources and its MDL modules.
CODE_SUFFIXES: Final = (".py", ".cpp", ".mdl")


def code_digest(files: Iterable[tuple[str, bytes]]) -> str:
  """Digest of code files given as (name, content), whatever their order."""
  digest = hashlib.blake2b(digest_size=12)
  for name, data in sorted(files):
    digest.update(f"{name}\0{len(data)}\0".encode())
    digest.update(data)
  return digest.hexdigest()


@functools.cache
def code_version(*packages: str) -> str:
  """`code_digest` of every source file of `packages` (dotted package names)."""
  files: list[tuple[str, bytes]] = []
  for package in packages:
    for root in importlib.import_module(package).__path__:
      for file in Path(root).rglob("*"):
        if file.suffix in CODE_SUFFIXES:
          files.append((f"{package}/{file.relative_to(root).as_posix()}", file.read_bytes()))
  return code_digest(files)
