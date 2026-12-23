"""Device assets shared by successive uploads (`AssetCache`, `rw.AssetCache`)."""

from __future__ import annotations

from typing import final

import numpy as np

from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuEnvironment, Meshes
from raywarp.core.pipeline.platform.kept import Kept
from raywarp.core.pipeline.textures.pool import PoolTexture
from raywarp.scene.model.report import LoadReport


@final
class AssetCache:
  """The device assets of the last scene uploaded with it: an edited scene uploaded again with the
  same cache reuses the meshes (with their acceleration structures), textures and environment maps
  whose content did not change, and shares their memory with the scene it replaces.

      assets = rw.AssetCache()
      scene = rw.upload(rw.formats.usd.load("stage.usda"), assets=assets)
      ...  # edit stage.usda
      scene = rw.upload(rw.formats.usd.load("stage.usda"), assets=assets)

  It holds these assets until the next upload or its own deletion. One upload at a time.

  Attributes:
    textures: the material textures.
    meshes: the mesh tables: one entry for all the meshes of a scene.
    tangents: their packed vertex tangents.
    environments: the environment maps and the report of their processing.
  """

  def __init__(self) -> None:
    """An empty cache."""
    self.textures: Kept[PoolTexture] = Kept()
    self.meshes: Kept[Meshes] = Kept()
    self.tangents: Kept[np.ndarray[[int], np.dtype[np.uint32]]] = Kept()
    self.environments: Kept[tuple[GpuEnvironment, LoadReport]] = Kept()

  def drop_unused(self) -> None:
    """Forgets the assets the upload that ends did not use."""
    for kept in (self.textures, self.meshes, self.tangents, self.environments):
      kept.drop_unused()
