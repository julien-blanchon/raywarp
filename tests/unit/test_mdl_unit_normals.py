"""The check of a normal map's blue channel decodes each file once per conversion."""

from __future__ import annotations

from unittest.mock import MagicMock

import numpy as np
from PIL import Image

from raywarp.formats.usd.materials.mdl import dag


def test_a_normal_map_shared_by_materials_is_decoded_once(tmp_path, monkeypatch) -> None:
  flat, packed = tmp_path / "flat.png", tmp_path / "packed.png"
  Image.fromarray(np.full((8, 8, 3), (128, 128, 255), np.uint8)).save(flat)
  Image.fromarray(np.full((8, 8, 3), (128, 128, 40), np.uint8)).save(packed)  # blue: roughness
  decoded = []
  decode = dag.imaging.decode_base
  monkeypatch.setattr(dag.imaging, "decode_base", lambda s, i: decoded.append(s.path) or decode(s, i))
  nothing = MagicMock()
  answers: dict[str, bool] = {}
  for _ in range(3):  # the readers of three materials
    reader = dag.Dag(nothing, nothing, nothing, {}, answers, udims={})
    assert reader._has_unit_z(dag.TexDecl(str(flat)))
    assert not reader._has_unit_z(dag.TexDecl(str(packed)))
  assert decoded == [str(flat), str(packed)]
