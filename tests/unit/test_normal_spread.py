"""The spread of a normal map's averaged normals reaches the shaded roughness however the map is
stored (`textures.pool.NormalStorage`): BC5 drops it, so a roughness map must then carry it."""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Callable, Sequence
from typing import Final, cast

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.types import TEX_LAYOUT_BC5_NORMAL, TEX_LAYOUT_ONE, TexRole
from raywarp.core.pipeline.platform import device as platform_device
from raywarp.core.pipeline.platform.kept import Kept
from raywarp.core.pipeline.textures import compressed, pool, uploader
from raywarp.core.pipeline.textures.cache import UncompressedLevel
from raywarp.core.pipeline.textures.formats import TextureStorage
from raywarp.core.pipeline.upload.materials import MaterialTables, material_tables
from raywarp.scene.model.material import OpenPbrExtras
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import Slot, TextureRef

CPU = wp.get_device("cpu")
SIZE: Final = 128
ROUGHNESS: Final = 0.3
# A mip level whose texels each average many normals.
COARSE: Final = 3


@pytest.fixture(autouse=True)
def _cuda_storage(monkeypatch: pytest.MonkeyPatch) -> None:
  """Stores the textures as on CUDA, their blocks replaced by the texels they encode, and keeps the
  host textures in place of the GPU ones."""
  caps = dataclasses.replace(platform_device.device_caps(CPU), kind="cuda", device_textures=True)
  for module in (pool, uploader):
    monkeypatch.setattr(module, "device_caps", lambda _device: caps)
  monkeypatch.setattr(compressed, "encode_chain_gpu", lambda levels, _fmt, *, device: list(levels))
  monkeypatch.setattr(pool, "cache_dir", lambda: None)
  monkeypatch.setattr(uploader.TextureUploader, "add", lambda _self, host: uploader.CoreTexture(host, host.layout, host.size))


def _normal_map(tilt: float) -> np.ndarray[[int, int, int], np.dtype[np.uint8]]:
  """A normal map of alternating texels tilted by +-`tilt` degrees: its mips are flat and short."""
  a = np.radians(tilt)
  texels = np.rint((np.array([[np.sin(a), 0, np.cos(a)], [-np.sin(a), 0, np.cos(a)]]) + 1.0) * 127.5).astype(np.uint8)
  return texels[np.add.outer(np.arange(SIZE), np.arange(SIZE)) % 2]


def _tables(materials: Callable[[rw.scene.SceneBuilder], Sequence[rw.Material]]) -> MaterialTables[int]:
  """The core tables of the `materials` added to a builder, block compression on."""
  b = rw.scene.SceneBuilder()
  for material in materials(b):
    b.add_material(material)
  storage = TextureStorage(compression="auto")
  tables = material_tables(b.build(), LoadReport(), kept=Kept(), device=CPU, storage=storage)
  return cast("MaterialTables[int]", tables)


def _texel(tables: MaterialTables[int], material: int, role: TexRole, level: int) -> np.ndarray[[4], np.dtype[np.float64]]:
  """The unit texel the shader reads in `level` of a material's texture (`texture.apply_layout`)."""
  core = int(tables.texid[material, role])
  host = cast("uploader.HostTexture", tables.pool.textures[core])
  stored = cast("UncompressedLevel", host.levels[level])[0, 0].astype(np.float64) / 255.0
  if host.layout & TEX_LAYOUT_BC5_NORMAL:
    x, y = stored[:2] * 2.0 - 1.0
    return np.array([*stored[:2], np.sqrt(max(1.0 - x * x - y * y, 0.0)) * 0.5 + 0.5, 1.0])
  codes = [(host.layout >> (3 * k)) & 7 for k in range(4)]
  return np.array([1.0 if c == TEX_LAYOUT_ONE else stored[c] for c in codes])


def _shaded_roughness(tables: MaterialTables[int], material: int, level: int, role: TexRole = TexRole.NORMAL) -> float:
  """The roughness shaded in `level`: the map's, widened by the length of the averaged normal."""
  rough = float(tables.derived.specular_roughness[material])
  if role == TexRole.COAT_NORMAL:
    rough = float(tables.derived.coat_roughness[material])
  elif tables.texid[material, TexRole.ORM] >= 0:
    rough *= float(_texel(tables, material, TexRole.ORM, level)[1]) * float(tables.tex_affine[material, TexRole.ORM, 0, 1])
  x, y, z = (_texel(tables, material, role, level)[:3] * 2.0 - 1.0).tolist()
  return _widened(rough, math.hypot(x, y, z))


def _widened(roughness: float, length: float) -> float:
  """`roughness` widened by the Toksvig variance of a mean normal of `length`."""
  length = min(length + 2.0 / 255.0, 1.0)
  return (roughness**4 + (1.0 - length) / length) ** 0.25


def _material(b: rw.scene.SceneBuilder, tilt: float, *, scale: float = 1.0) -> rw.Material:
  """A material of a bumpy normal map and a roughness map of `ROUGHNESS`, read times `scale`."""
  data = np.zeros((SIZE, SIZE, 3), np.uint8)
  data[..., 1] = round(ROUGHNESS * 255)
  data[0, 0] = 255  # not one value: a constant map folds into the material's scalar
  rough = TextureRef(b.add_texture(data, colorspace="linear"), channel=1, scale=(scale,) * 4)
  normal = TextureRef(b.add_texture(_normal_map(tilt), colorspace="linear"), scale=(2.0,) * 4, bias=(-1.0,) * 4)
  return (
    rw.Material(specular_roughness=1.0).with_texture(Slot.GEOMETRY_NORMAL, normal).with_texture(Slot.SPECULAR_ROUGHNESS, rough)
  )


def test_the_spread_of_bc5_normals_widens_the_roughness_mips():
  """A bumpy normal map in BC5 shades its small mips as rough as its bumps, not as a mirror's
  grain; its finest level keeps the roughness map's own value."""
  tables = _tables(lambda b: [_material(b, 30.0)])
  host = cast("uploader.HostTexture", tables.pool.textures[int(tables.texid[0, TexRole.NORMAL])])
  assert host.texels.compression == "bc5"
  assert _texel(tables, 0, TexRole.ORM, 0)[1] == pytest.approx(ROUGHNESS, abs=0.01)
  assert _shaded_roughness(tables, 0, COARSE) == pytest.approx(_widened(ROUGHNESS, math.cos(math.radians(30.0))), abs=0.01)


def test_a_roughness_map_shared_by_two_normal_maps_carries_each_spread():
  """One roughness image read with two normal maps, and with none, is stored once per spread."""

  def materials(b: rw.scene.SceneBuilder) -> list[rw.Material]:
    first = _material(b, 30.0)
    steep = TextureRef(b.add_texture(_normal_map(50.0), colorspace="linear"), scale=(2.0,) * 4, bias=(-1.0,) * 4)
    plain = dataclasses.replace(first, textures=tuple(t for t in first.textures if t[0] != Slot.GEOMETRY_NORMAL))
    return [first, plain.with_texture(Slot.GEOMETRY_NORMAL, steep), plain]

  tables = _tables(materials)
  assert len(set(tables.texid[:, TexRole.ORM].tolist())) == 3
  for material, tilt in ((0, 30.0), (1, 50.0)):
    want = _widened(ROUGHNESS, math.cos(math.radians(tilt)))
    assert _shaded_roughness(tables, material, COARSE) == pytest.approx(want, abs=0.01)
  assert _texel(tables, 2, TexRole.ORM, COARSE)[1] == pytest.approx(ROUGHNESS, abs=0.02)


@pytest.mark.parametrize("case", ["no roughness map", "scaled roughness", "anisotropic", "coat"])
def test_a_spread_no_roughness_map_can_carry_stays_in_the_normal_map(case: str):
  """The normal map then keeps its normals' length, uncompressed, and the shader widens from it."""

  def materials(b: rw.scene.SceneBuilder) -> list[rw.Material]:
    material = _material(b, 30.0, scale=0.5 if case == "scaled roughness" else 1.0)
    normal = dict(material.textures)[Slot.GEOMETRY_NORMAL]
    if case == "no roughness map":
      return [rw.Material(specular_roughness=ROUGHNESS, textures=((Slot.GEOMETRY_NORMAL, normal),))]
    if case == "anisotropic":
      return [dataclasses.replace(material, extras=OpenPbrExtras(specular_roughness_anisotropy=0.5))]
    if case == "coat":
      extras = OpenPbrExtras(textures=(("geometry_coat_normal", normal),))
      return [rw.Material(coat_weight=1.0, coat_roughness=ROUGHNESS, extras=extras)]
    return [material]

  tables = _tables(materials)
  role = TexRole.COAT_NORMAL if case == "coat" else TexRole.NORMAL
  host = cast("uploader.HostTexture", tables.pool.textures[int(tables.texid[0, role])])
  assert host.texels.compression == "none"
  base = ROUGHNESS * (0.5 if case == "scaled roughness" else 1.0)
  want = _widened(base, math.cos(math.radians(30.0)))
  assert _shaded_roughness(tables, 0, COARSE, role) == pytest.approx(want, abs=0.01)


def test_bounces_read_the_roughness_without_the_spread_it_carries():
  """The fourth scale of the ORM texel map takes the spread out of the smallest mips, where the wide
  rays of the bounces read: they shade no spread, as with an uncompressed normal map."""
  tables = _tables(lambda b: [_material(b, 30.0)])
  widened = _texel(tables, 0, TexRole.ORM, COARSE)[1]
  assert widened * tables.tex_affine[0, TexRole.ORM, 0, 3] == pytest.approx(ROUGHNESS, abs=0.01)
