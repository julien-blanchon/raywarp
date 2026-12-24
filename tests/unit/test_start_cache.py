"""What a second start reads from the bake cache instead of computing it: the meshes' packed
normals and UVs (`upload/meshes._cached_pack`), their tangents
(`upload/meshes.cached_tangents`) and the cut-outs' micromap levels (`omm/bake.face_levels`)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw
from raywarp.cache import prune
from raywarp.core.pipeline.upload import meshes as mesh_upload
from raywarp.core.trace import omm_sources
from raywarp.core.trace.optix.omm import bake as omm_bake
from raywarp.scene.model.material import RaywarpExt
from raywarp.scene.model.types import AlphaMode, Slot, TextureRef


@pytest.fixture(autouse=True)
def cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
  """An empty cache directory."""
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path))
  return tmp_path


def _entries(cache: Path, kind: str) -> list[Path]:
  return sorted((cache / "bakes" / kind).glob("*.npz"))


def _brushed(*, height: float = 0.2, roughness: float = 0.3, shear: float = 0.3) -> rw.Scene:
  """A bumpy square of brushed metal under a lamp."""
  n = 9
  u, v = np.meshgrid(np.linspace(0.0, 1.0, n), np.linspace(0.0, 1.0, n))
  points = np.stack([2.0 * u - 1.0, 2.0 * v - 1.0, height * np.sin(5.0 * u + 3.0 * v)], -1).reshape(-1, 3)
  corner = (np.arange(n - 1)[:, None] * n + np.arange(n - 1)).reshape(-1)
  tris = np.concatenate([corner[:, None] + np.array([0, 1, n + 1]), corner[:, None] + np.array([0, n + 1, n])])
  slope = np.stack([-2.5 * height * np.cos(5.0 * u + 3.0 * v), -1.5 * height * np.cos(5.0 * u + 3.0 * v), np.ones_like(u)], -1)
  normals = (slope / np.linalg.norm(slope, axis=-1, keepdims=True)).reshape(-1, 3)
  b = rw.SceneBuilder()
  brushed = rw.scene.OpenPbrExtras(specular_roughness_anisotropy=0.8)
  metal = rw.Material(base_color=(0.9, 0.7, 0.4), base_metalness=1.0, specular_roughness=roughness, extras=brushed)
  mesh = b.add_mesh(points, tris, normals=normals, uvs=np.stack([u + shear * v, v], -1).reshape(-1, 2))
  b.add_instance("mesh", mesh=mesh, material=b.add_material(metal))
  b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, intensity=2.0e4, radius=0.1, xform=np.c_[np.eye(3), [0.5, 0.5, 2.0]]))
  return b.build()


def _image(scene: rw.Scene) -> np.ndarray:
  """The linear image of a first start: a new upload (its own `AssetCache`) and a new renderer."""
  settings = rw.RenderSettings().replace(**{"outputs": rw.Outputs.of("hdr"), "gi.enabled": False})
  with rw.Renderer(
    rw.upload(scene, "cpu"), nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(32, 32), settings=settings
  ) as r:
    r.camera_pose.assign(np.array([[[0.0, 0.0, 3.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
    r.render()
    return required(r.outputs.hdr).numpy()


def test_a_second_start_reads_the_mesh_tables_and_draws_the_same_image(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  first = _image(_brushed())
  assert first.max() > 0.0
  entries = [*_entries(cache, "tangents"), *_entries(cache, "mesh_pack")]
  assert len(entries) == 2
  assert prune.sizes(cache)["bakes"] >= sum(e.stat().st_size for e in entries)  # `raywarp cache info`

  def computed(*_: object) -> None:
    raise AssertionError("a mesh table was computed again")

  monkeypatch.setattr(mesh_upload, "vertex_tangents", computed)
  monkeypatch.setattr(mesh_upload, "_pack", computed)
  np.testing.assert_array_equal(_image(_brushed()), first)


@pytest.mark.parametrize("kind", ["tangents", "mesh_pack"])
def test_the_mesh_tables_follow_the_mesh_and_not_the_material(cache: Path, kind: str) -> None:
  rw.upload(_brushed(), "cpu")
  rw.upload(_brushed(roughness=0.5), "cpu")
  assert len(_entries(cache, kind)) == 1
  rw.upload(_brushed(height=0.1), "cpu")
  assert len(_entries(cache, kind)) == 2
  rw.upload(_brushed(shear=0.1), "cpu")  # only its UVs
  assert len(_entries(cache, kind)) == 3


@pytest.mark.parametrize("kind", ["tangents", "mesh_pack"])
@pytest.mark.parametrize("damage", ["truncated", "another shape"])
def test_a_damaged_entry_is_made_again_and_says_so(cache: Path, damage: str, kind: str) -> None:
  first = _image(_brushed())
  (entry,) = _entries(cache, kind)
  stored = entry.read_bytes()
  if damage == "truncated":
    entry.write_bytes(stored[: len(stored) // 2])
  else:
    with np.load(entry) as found:
      np.savez(entry, **{name: found[name][:3] for name in found.files})
  with pytest.warns(RuntimeWarning, match="rebuilding it"):
    again = _image(_brushed())
  np.testing.assert_array_equal(again, first)
  assert entry.read_bytes() == stored


def _leaf(
  *, tiling: float = 1.0, side: float = 1.0, uv_side: float = 1.0, size: int = 64, hole: float = 0.1, color: float = 0.5
) -> rw.Scene:
  """A square cut out by a disk in its texture's alpha."""
  y, x = np.mgrid[0:size, 0:size] / size - 0.5
  texels = np.full((size, size, 4), 255, np.uint8)
  texels[..., 3] = np.where(x * x + y * y < hole, 255, 0)
  b = rw.SceneBuilder()
  ref = TextureRef(b.add_texture(texels), channel=3, uv_xform=((tiling, 0.0, 0.0), (0.0, tiling, 0.0)))
  cut = rw.Material(base_color=(color, color, color), ext=RaywarpExt(alpha_mode=AlphaMode.MASK, alpha_cutoff=0.5))
  points = side * np.array([[-1.0, -1.0, 0.0], [1.0, -1.0, 0.0], [1.0, 1.0, 0.0], [-1.0, 0.7, 0.0]])
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 0.85]])
  mesh = b.add_mesh(points, [[0, 1, 2], [0, 2, 3]], uvs=uvs * uv_side)
  b.add_instance("mesh", mesh=mesh, material=b.add_material(cut.with_texture(Slot.GEOMETRY_OPACITY, ref)))
  return b.build()


def _bake(scene: rw.Scene) -> omm_bake.Bake:
  """The micromaps a first start bakes for the cut-out (their input is CPU work too; only the array
  built from them needs OptiX)."""
  gpu = rw.upload(scene, "cpu")
  source = omm_sources.source_of(omm_sources.host_tables(gpu), 0)
  assert source is not None
  return omm_bake.bake(gpu.meshes, source, gpu.textures[source.texture], device=wp.get_device("cpu"))


def test_a_second_start_reads_the_levels_and_bakes_the_same_micromaps(cache: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  first = _bake(_leaf())
  (entry,) = _entries(cache, "omm_levels")
  assert prune.sizes(cache)["bakes"] >= entry.stat().st_size
  for micromaps in _entries(cache, "omm"):
    micromaps.unlink()  # so that the second start bakes them from the stored levels
  monkeypatch.setattr(omm_bake, "micro_levels", None)  # a launch of it would raise
  again = _bake(_leaf())
  for name in ("data", "desc", "index"):
    np.testing.assert_array_equal(getattr(again, name).numpy(), getattr(first, name).numpy())
  assert (again.histogram, again.faces, again.micro) == (first.histogram, first.faces, first.micro)


def test_the_levels_follow_the_cut_out_and_not_the_color(cache: Path) -> None:
  _bake(_leaf())
  _bake(_leaf(color=0.2))
  assert len(_entries(cache, "omm_levels")) == 1
  changes = (_leaf(tiling=3.0), _leaf(side=2.0), _leaf(uv_side=2.0), _leaf(size=128), _leaf(hole=0.05))
  for count, changed in enumerate(changes, start=2):
    _bake(changed)
    assert len(_entries(cache, "omm_levels")) == count


def test_damaged_levels_are_made_again_and_it_says_so(cache: Path) -> None:
  first = _bake(_leaf())
  (entry,) = _entries(cache, "omm_levels")
  np.savez(entry, levels=np.zeros(7, np.int8))
  with pytest.warns(RuntimeWarning, match="unusable omm_levels entry; rebuilding it"):
    again = _bake(_leaf())
  assert again.micro == first.micro
