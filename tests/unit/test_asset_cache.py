"""`rw.AssetCache`: what a second upload reuses of the first."""

import numpy as np

import raywarp as rw
from raywarp.scene.model.material import Slot, TextureRef

QUAD = np.array([[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.5, 0.5, 0.0], [-0.5, 0.5, 0.0]], np.float32)
TRIS = np.array([[0, 1, 2], [0, 2, 3]], np.int32)


def _scene(*, edited: bool = False, moved: bool = False) -> rw.Scene:
  """Two textured quads under a sky; `edited`: the second texture's texels, `moved`: a vertex."""
  b = rw.SceneBuilder()
  rng = np.random.default_rng(0)
  first, second = rng.integers(0, 256, (2, 8, 8, 4), dtype=np.uint8)
  if edited:
    second = 255 - second
  points = QUAD * 2.0 if moved else QUAD
  mesh = b.add_mesh(points, TRIS, uvs=QUAD[:, :2] + 0.5)
  for texels in (first, second):
    ref = TextureRef(b.add_texture(texels, colorspace="srgb"))
    b.add_instance("mesh", mesh=mesh, material=b.add_material(rw.Material().with_texture(Slot.BASE_COLOR, ref)))
  sky = rng.random((8, 16, 3)).astype(np.float32)
  b.add_environment(rw.scene.EnvironmentLight(texture=b.add_texture(sky, colorspace="lin_rec709_scene")))
  return b.build()


def test_an_edited_scene_reuses_what_did_not_change():
  """After a texture edit the meshes, the other texture and the environment are the same objects;
  after a mesh edit the meshes are new."""
  assets = rw.AssetCache()
  before = rw.upload(_scene(), "cpu", assets=assets)
  after = rw.upload(_scene(edited=True), "cpu", assets=assets)
  assert after.meshes is before.meshes
  assert after.environment.maps is before.environment.maps
  assert after.textures[1] is before.textures[1] and after.textures[2] is not before.textures[2]
  fresh = rw.upload(_scene(edited=True), "cpu")
  assert fresh.meshes is not after.meshes
  np.testing.assert_array_equal(after.tex_size.numpy(), fresh.tex_size.numpy())
  assert rw.upload(_scene(moved=True), "cpu", assets=assets).meshes is not after.meshes


def test_the_cache_holds_the_last_scene_only():
  """An upload forgets the assets of the one before that it does not use."""
  assets = rw.AssetCache()
  original = rw.upload(_scene(), "cpu", assets=assets).textures[2]
  rw.upload(_scene(edited=True), "cpu", assets=assets)
  assert rw.upload(_scene(), "cpu", assets=assets).textures[2] is not original
