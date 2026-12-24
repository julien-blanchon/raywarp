"""Device assets shared by successive uploads (`AssetCache`, `rw.AssetCache`)."""

from __future__ import annotations

from typing import final

import numpy as np

from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuEnvironment, Meshes
from raywarp.core.pipeline.platform.kept import Kept
from raywarp.core.pipeline.textures.pool import PoolTexture
from raywarp.core.pipeline.upload.meshes import table_digests
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.tables import Meshes as HostMeshes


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
    self._digests: tuple[HostMeshes, dict[str, str]] | None = None

  def mesh_digests(self, meshes: HostMeshes) -> dict[str, str]:
    """`table_digests` of `meshes`, kept for the next upload when nobody can write to them."""
    if self._digests is None or self._digests[0] is not meshes:
      digests = table_digests(meshes)
      if any(column.flags["WRITEABLE"] for column in meshes.arrays().values()):
        return digests
      self._digests = meshes, digests
    return self._digests[1]

  def drop_unused(self) -> None:
    """Forgets the assets the upload that ends did not use."""
    for kept in (self.textures, self.meshes, self.tangents, self.environments):
      kept.drop_unused()
