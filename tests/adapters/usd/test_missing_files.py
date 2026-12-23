"""A file a stage names that cannot be found: one error listing them all, or the load report."""

from pathlib import Path

import pytest

import raywarp as rw

_REPORT = rw.SceneOptions(missing_files="report")

_STAGE = """#usda 1.0
(
  subLayers = [@./no_layer.usda@]
)
def Xform "World" {
  def Mesh "Ref" (references = @./no_ref.usda@) {}
  def Xform "Pay" (payload = @./no_payload.usd@</X>) {}
  def Sphere "Ball" {}
  def DomeLight "Dome" {
    asset inputs:texture:file = @../hdri/sky.hdr@
  }
  def DomeLight "Plain" {
    asset inputs:texture:file = @@
  }
}
"""


def test_every_missing_file_is_named_in_one_error(tmp_path: Path) -> None:
  """A stage rendered without its sky, references, payloads and sublayers, in silence."""
  path = tmp_path / "scene.usda"
  path.write_text(_STAGE)
  with pytest.raises(FileNotFoundError) as error:
    rw.formats.usd.load(path, cache=None)
  text = str(error.value)
  assert "4 file(s)" in text
  assert "/World/Dome: ../hdri/sky.hdr" in text and f"/World/Ref: {tmp_path}/no_ref.usda" in text
  assert "no_payload.usd" in text and "no_layer.usda" in text


def test_a_cached_scene_without_its_files_still_raises(tmp_path: Path) -> None:
  """The scene loaded and cached without its files is not the one a default load returns."""
  path = tmp_path / "scene.usda"
  path.write_text(_STAGE)
  for _ in range(2):  # built, then from the cache
    scene = rw.formats.usd.load(path, cache=tmp_path, options=_REPORT)
    assert len(scene.report.missing) == 4 and scene.ninstance == 1
  with pytest.raises(FileNotFoundError):
    rw.formats.usd.load(path, cache=tmp_path)
