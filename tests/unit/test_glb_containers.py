"""Damaged GLB containers are refused."""

from __future__ import annotations

import struct
from pathlib import Path

import pytest

from raywarp.formats.gltf import reader

_JSON, _BIN = 0x4E4F534A, 0x004E4942


@pytest.mark.parametrize(
  "data",
  [
    b"glTF\x02\x00",
    struct.pack("<4sII", b"glTF", 1, 12),
    struct.pack("<4sII", b"glTF", 2, 12),
    struct.pack("<4sIIII", b"glTF", 2, 20, 0, _BIN),
    struct.pack("<4sIIII", b"glTF", 2, 24, 100, _JSON) + b"{}  ",
  ],
  ids=["short header", "version 1", "no chunk", "binary chunk first", "truncated JSON"],
)
def test_a_malformed_container_is_refused(tmp_path: Path, data: bytes) -> None:
  path = tmp_path / "bad.glb"
  path.write_bytes(data)
  with pytest.raises(ValueError):
    reader.Gltf(path)


def test_a_document_that_is_no_object_is_refused(tmp_path: Path) -> None:
  path = tmp_path / "bad.gltf"
  path.write_bytes(b"[1, 2, 3]")
  with pytest.raises(ValueError):
    reader.Gltf(path)
