"""`rw.AssetCache`: what a second upload reuses of the first."""

import dataclasses

import numpy as np
from PIL import Image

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


def _built(files, order=(0, 1), scale=1.0, previous=None) -> rw.Scene:
  """A quad for each of the image `files`, in `order`."""
  b = rw.SceneBuilder()
  mesh = b.add_mesh(QUAD * scale, TRIS, uvs=QUAD[:, :2] + 0.5)
  for k in order:
    ref = TextureRef(b.add_texture(files[k]))
    b.add_instance("mesh", mesh=mesh, material=b.add_material(rw.Material().with_texture(Slot.BASE_COLOR, ref)))
  return b.build(previous=previous)


def test_a_build_takes_the_unchanged_meshes_and_images_of_the_previous_one(tmp_path):
  """The same arrays when none changed; else those of a build of its own."""
  texels = np.random.default_rng(0).integers(0, 256, (3, 8, 8, 3), dtype=np.uint8)
  files = [tmp_path / "a.png", tmp_path / "b.png"]
  for file, image in zip(files, texels, strict=False):
    Image.fromarray(image).save(file)
  first = _built(files)
  blob = first.images.data.copy()
  again = _built(files, previous=first)
  assert again.meshes is first.meshes
  assert np.shares_memory(again.images.data, first.images.data)

  def check(**change):
    after, alone = _built(files, previous=first, **change).arrays(), _built(files, **change).arrays()
    assert after.keys() == alone.keys()
    for column, values in alone.items():
      np.testing.assert_array_equal(after[column], values, err_msg=column)

  check(scale=2.0)
  check(order=(1, 0))
  check(order=(0,))
  Image.fromarray(texels[2]).save(files[1])
  check()
  np.testing.assert_array_equal(first.images.data, blob)


def test_meshes_edited_in_place_are_uploaded_again():
  """Digests are kept for a table nobody can write to; an array made writable is read again."""
  assets = rw.AssetCache()
  scene = _scene()
  before = rw.upload(scene, "cpu", assets=assets)
  assert rw.upload(scene, "cpu", assets=assets).meshes is before.meshes
  scene.meshes = dataclasses.replace(scene.meshes, points=scene.meshes.points.copy())
  assert rw.upload(scene, "cpu", assets=assets).meshes is before.meshes
  scene.meshes.points[0, 2] += 1.0
  assert rw.upload(scene, "cpu", assets=assets).meshes is not before.meshes
