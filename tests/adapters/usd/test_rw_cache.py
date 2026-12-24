"""Host-only cache failure and atomic-replacement regressions; no rendering or USD required."""

from __future__ import annotations

import dataclasses
import json
import os
import struct
import time
from pathlib import Path
from typing import BinaryIO, Literal

import numpy as np
import pytest

from raywarp.cache import code_version
from raywarp.scene.model import rayw
from raywarp.scene.model.types import ALIGN, Json

# A build start after every file of a test was written.
_LATER = 1 << 62


def _file(path: Path, arrays: dict[str, Json], *, meta: dict[str, Json] | None = None, bin_version: int = rayw.VERSION) -> None:
  """Write a controlled cache header over a 256-byte array region."""
  data = json.dumps({"version": rayw.VERSION, "arrays": arrays, "meta": meta}).encode()
  head = rayw.MAGIC + struct.pack("<I", bin_version)
  path.write_bytes(head + bytes(2 * ALIGN - len(head)) + data + struct.pack("<QQ8s", 2 * ALIGN, len(data), rayw.END))


def _save(path: Path, arrays: dict[str, np.ndarray], header: dict[str, Json] | None = None) -> None:
  """Writes `arrays` as a `.rayw` file."""
  with rayw.Writer(path) as writer:
    for name, array in arrays.items():
      writer.write(name, array)
    writer.close(header or {})


def _fresh(path: Path, key: rayw.CacheKey) -> bool:
  """Whether the file at `path` was built for `key` from files that have not changed."""
  found = rayw.load_cached(path, key)
  return found is not None and found[2]


def test_load_keeps_one_generation_during_atomic_replace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  path, replacement = tmp_path / "scene.rayw", tmp_path / "replacement.rayw"
  _save(path, {"a": np.array([11, 12], np.int32)}, {"generation": "old"})
  _save(replacement, {"a": np.array([21, 22], np.int32)}, {"generation": "new"})
  memmap = np.memmap

  def replace_before_mapping(
    file: str | os.PathLike[str] | BinaryIO, *, dtype: type[np.uint8], mode: Literal["r"]
  ) -> np.memmap:
    replacement.replace(path)
    return memmap(file, dtype=dtype, mode=mode)

  with monkeypatch.context() as patch:
    patch.setattr(np, "memmap", replace_before_mapping)
    arrays, header = rayw.load(path)
  assert header["generation"] == "old"
  np.testing.assert_array_equal(arrays["a"], [11, 12])
  with pytest.raises(ValueError, match="read-only"):
    arrays["a"][0] = 0
  assert isinstance(arrays["a"].base.base, np.memmap)
  current, header = rayw.load(path)
  assert header["generation"] == "new"
  np.testing.assert_array_equal(current["a"], [21, 22])


@pytest.mark.parametrize(
  "entry",
  [
    ["u1", [-1], ALIGN],
    ["u1", [True], ALIGN],
    ["u1", [1], -ALIGN],
    ["u1", [1], ALIGN + 1],
    ["u1", [1], 2 * ALIGN],  # header bytes, not array storage
    ["u1", [ALIGN + 1], ALIGN],
    ["u1", [1 << 65], ALIGN],
    ["u1", [0, 1 << 50], ALIGN],
    ["O", [1], ALIGN],
    ["V0", [1], ALIGN],
    ["not-a-dtype", [1], ALIGN],
  ],
)
def test_malformed_array_rejected(tmp_path: Path, entry: Json) -> None:
  path = tmp_path / "scene.rayw"
  _file(path, {"a": entry})
  with pytest.raises(ValueError):
    rayw.load(path)


def test_empty_and_scalar_arrays_round_trip(tmp_path: Path) -> None:
  path = tmp_path / "scene.rayw"
  _save(path, {"scalar": np.array(3.5), "empty": np.empty((0, 3), np.float32)})
  arrays, _ = rayw.load(path)
  assert arrays["scalar"].shape == () and arrays["scalar"].item() == 3.5
  assert arrays["empty"].shape == (0, 3)


@pytest.mark.parametrize("tail", [b"", b"broken", struct.pack("<QQ8s", 1 << 63, 1 << 63, rayw.END)])
def test_truncated_or_out_of_bounds_header_rejected(tmp_path: Path, tail: bytes) -> None:
  path = tmp_path / "scene.rayw"
  path.write_bytes(rayw.MAGIC + (bytes(ALIGN) if len(tail) > 8 else b"") + tail)
  with pytest.raises(ValueError):
    rayw.read_header(path)
  assert not _fresh(path, rayw.CacheKey(adapter="test", source="source", options={}, code="test"))


@pytest.mark.parametrize("dependencies", [None, {}, "missing", [None], [["source", True, 1]]])
def test_malformed_dependency_record_is_not_fresh(tmp_path: Path, dependencies: Json) -> None:
  path = tmp_path / "scene.rayw"
  key = rayw.CacheKey(adapter="test", source="source", options={}, code="test")
  _file(path, {}, meta={"cache": {"key": key.to_json(), "dependencies": dependencies}})
  assert not _fresh(path, key)


def test_freshness_includes_missing_and_changed_sources(tmp_path: Path) -> None:
  path, source = tmp_path / "scene.rayw", tmp_path / "source"
  key = rayw.CacheKey(adapter="test", source=str(source), options={}, code="test")
  meta: dict[str, Json] = {}
  rayw.record(meta, key, [str(source)], since_ns=_LATER)
  _file(path, {}, meta=meta)
  assert _fresh(path, key)
  source.write_text("new")
  assert not _fresh(path, key)
  rayw.record(meta, key, [str(source)], since_ns=_LATER)
  _file(path, {}, meta=meta)
  assert _fresh(path, key)
  source.write_text("changed")
  assert not _fresh(path, key)


def test_a_source_edited_during_the_read_is_recorded_unknown(tmp_path: Path) -> None:
  """A dependency modified after the build started reading may have been read before its edit:
  it is recorded unknown, so the next load rebuilds (an untouched one stays fresh)."""
  path, edited, kept = tmp_path / "scene.rayw", tmp_path / "edited", tmp_path / "kept"
  kept.write_text("kept")
  started = time.time_ns()
  edited.write_text("edited during the read")
  later = started + 1_000_000_000  # stamped after the start whatever the file system's tick
  os.utime(edited, ns=(later, later))
  key = rayw.CacheKey(adapter="test", source=str(edited), options={}, code="test")
  meta: dict[str, Json] = {}
  rayw.record(meta, key, [str(edited), str(kept)], since_ns=started)
  _file(path, {}, meta=meta)
  assert not _fresh(path, key)
  rayw.record(meta, key, [str(kept)], since_ns=started)
  _file(path, {}, meta=meta)
  assert _fresh(path, key)


def test_a_changed_source_keeps_the_arrays_and_another_key_does_not(tmp_path: Path) -> None:
  path, source = tmp_path / "scene.rayw", tmp_path / "source"
  key = rayw.CacheKey(adapter="test", source=str(source), options={}, code="test")
  meta: dict[str, Json] = {}
  rayw.record(meta, key, [str(source)], since_ns=_LATER)
  _save(path, {"a": np.arange(5).astype(np.int32)}, {"meta": meta})
  for unchanged in (True, False):
    found = rayw.load_cached(path, key)
    assert found is not None and found[2] is unchanged
    np.testing.assert_array_equal(found[0]["a"], np.arange(5))
    source.write_text("new")
  assert rayw.load_cached(path, dataclasses.replace(key, code="other")) is None
  assert rayw.load_cached(tmp_path / "missing.rayw", key) is None


def test_a_failed_write_leaves_no_file(tmp_path: Path) -> None:
  with pytest.raises(OSError, match="no space"), rayw.Writer(tmp_path / "scene.rayw") as writer:
    writer.write("a", np.zeros(1, np.uint8))
    raise OSError("no space")
  assert not list(tmp_path.iterdir())


def test_only_the_last_array_grows(tmp_path: Path) -> None:
  path = tmp_path / "scene.rayw"
  with rayw.Writer(path) as writer:
    assert writer.extend("blob", [np.array([1, 2], np.uint8), np.array([3], np.uint8)]) == 0
    assert writer.extend("blob", [np.array([4], np.uint8)]) == ALIGN
    writer.write("a", np.array([5], np.int32))
    with pytest.raises(ValueError, match="last array"):
      writer.extend("blob", [np.array([6], np.uint8)])
    writer.close({})
  arrays, _ = rayw.load(path)
  assert arrays["blob"][:4].tolist() == [1, 2, 3, 0] and arrays["blob"][ALIGN] == 4 and arrays["a"].tolist() == [5]


def test_code_digest_names_the_files_and_their_content() -> None:
  digest = code_version.code_digest
  files = [("p/a.py", b"x = 1\n"), ("p/m.mdl", b"mdl 1.7;")]
  assert digest(files) == digest(files[::-1])
  assert digest(files) != digest([("p/a.py", b"x = 2\n"), files[1]])
  assert digest(files) != digest([("p/b.py", b"x = 1\n"), files[1]])


def test_code_version_reads_python_and_mdl_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  package = tmp_path / "pkg_w17"
  (package / "lib").mkdir(parents=True)
  (package / "__init__.py").write_text("X = 1\n")
  (package / "lib" / "m.mdl").write_text("mdl 1.7;")
  (package / "notes.txt").write_text("ignored")
  monkeypatch.syspath_prepend(str(tmp_path))
  files = [("pkg_w17/__init__.py", b"X = 1\n"), ("pkg_w17/lib/m.mdl", b"mdl 1.7;")]
  assert code_version.code_version("pkg_w17") == code_version.code_digest(files)
  with pytest.raises(ModuleNotFoundError):
    code_version.code_version("pkg_w17_missing")


def test_installed_versions_reads_dist_info() -> None:
  found = rayw.installed_versions("numpy", "pytest", "no-such-distribution-w17")
  assert found["numpy"] == np.__version__ and found["pytest"] == pytest.__version__
  assert found["no-such-distribution-w17"] == "none"


def _key(source: Path, *, options: int = 1, code: str = "c", library: str = "1") -> rayw.CacheKey:
  return rayw.CacheKey(adapter="test", source=str(source), options={"o": options}, code=code, libraries={"lib": library})


def test_moved_scene_stays_fresh_and_other_libraries_do_not(tmp_path: Path) -> None:
  """Dependencies are recorded relative to the source's directory: the tree read elsewhere (another
  machine's mount) is fresh; a library version, option or code change is not."""
  tree = tmp_path / "a" / "scene"
  (tree / "tex").mkdir(parents=True)
  source = tree / "scene.usda"
  source.write_text("root")
  (tree / "tex" / "t.png").write_bytes(b"png")
  path = tmp_path / "scene.rayw"
  meta: dict[str, Json] = {}
  rayw.record(
    meta, _key(source), [str(source), str(tree / "tex" / "t.png"), str(tmp_path / "a" / "absent.png")], since_ns=_LATER
  )
  _file(path, {}, meta=meta)
  assert _fresh(path, _key(source))
  moved = tmp_path / "b" / "scene"
  moved.parent.mkdir()
  (tmp_path / "a" / "scene").rename(moved)  # rename keeps the mtimes
  assert _fresh(path, _key(moved / "scene.usda"))
  assert not _fresh(path, _key(moved / "other.usda"))
  assert not _fresh(path, _key(moved / "scene.usda", library="2"))
  assert not _fresh(path, _key(moved / "scene.usda", options=2))
  assert not _fresh(path, _key(moved / "scene.usda", code="d"))
  (tmp_path / "a" / "absent.png").write_bytes(b"new")  # missing at build time (outside: absolute)
  assert not _fresh(path, _key(moved / "scene.usda"))


def test_list_files_matches_stat_files(tmp_path: Path) -> None:
  (tmp_path / "d").mkdir()
  (tmp_path / "d" / "a").write_bytes(b"1")
  (tmp_path / "b").write_bytes(b"22")
  (tmp_path / "link").symlink_to(tmp_path / "b")
  paths = [str(tmp_path / n) for n in ("d/a", "b", "link", "d", "missing", "gone/x")]
  assert rayw.list_files(paths) == [next(d for d in rayw.stat_files(paths) if d.path == p) for p in paths]


def test_dependencies_outside_the_source_tree_stay_absolute(tmp_path: Path) -> None:
  """A file outside the source's directory is recorded by its absolute path: the tree mounted
  elsewhere still checks the same file (a relative `../..` path would point somewhere else)."""
  tree = tmp_path / "a" / "scene"
  tree.mkdir(parents=True)
  source = tree / "scene.usda"
  source.write_text("root")
  outside = tmp_path / "shared" / "lib.mdl"
  meta: dict[str, Json] = {}
  rayw.record(meta, _key(source), [str(source), str(outside)], since_ns=_LATER)
  entry = meta["cache"]
  assert isinstance(entry, dict)
  assert entry["dependencies"] == [
    ["scene.usda", *rayw.stat_files([str(source)])[0].to_json(tree)[1:]],
    [str(outside), -1, -1, 0, 0],
  ]
  deeper = tmp_path / "b" / "c" / "scene"
  deeper.parent.mkdir(parents=True)
  tree.rename(deeper)
  path = tmp_path / "scene.rayw"
  _file(path, {}, meta=meta)
  assert _fresh(path, _key(deeper / "scene.usda"))
  outside.parent.mkdir()
  outside.write_text("now present")
  assert not _fresh(path, _key(deeper / "scene.usda"))


def test_mdl_cache_write_leaves_no_temporary_file(tmp_path: Path) -> None:
  """An MDL cache write that fails with something else than an OSError (a bad array for
  `np.save`) leaves no temporary file behind; the cache files get the user's umask, as the other
  caches' (not mkstemp's 0600: a cache directory shared by users)."""
  from raywarp.cache.paths import write_atomic
  from raywarp.formats.usd.materials.mdl import bake

  def fails(_f: object) -> None:
    raise ValueError("not an array")

  with pytest.raises(ValueError, match="not an array"):
    write_atomic(tmp_path / "entry.npy", fails, "bake cache")
  assert list(tmp_path.iterdir()) == []
  bake.save(tmp_path / "entry.npy", np.zeros((1, 1, 1), np.float32))
  umask = os.umask(0)
  os.umask(umask)
  assert [p.name for p in tmp_path.iterdir()] == ["entry.npy"]
  assert (tmp_path / "entry.npy").stat().st_mode & 0o777 == 0o666 & ~umask


def test_binary_header_version_mismatch_is_rejected(tmp_path: Path) -> None:
  """Binary header version bytes [4:8] must match `VERSION`, not only the JSON trailer."""
  path, source = tmp_path / "scene.rayw", tmp_path / "source"
  source.write_text("ok")
  key = _key(source)
  meta: dict[str, Json] = {}
  rayw.record(meta, key, [str(source)], since_ns=_LATER)
  _file(path, {}, meta=meta, bin_version=rayw.VERSION - 1)
  with pytest.raises(ValueError, match="version"):
    rayw.read_header(path)
  with pytest.raises(ValueError, match="version"):
    rayw.load(path)
  assert not _fresh(path, key)
  assert rayw.load_cached(path, key) is None


def test_corrupt_views_are_not_loaded(tmp_path: Path) -> None:
  """A fresh `.rayw` whose array layout is corrupt triggers a rebuild (`load_cached` -> None)
  instead of crashing."""
  path, source = tmp_path / "scene.rayw", tmp_path / "source"
  source.write_text("ok")
  key = _key(source)
  meta: dict[str, Json] = {}
  rayw.record(meta, key, [str(source)], since_ns=_LATER)
  _file(path, {"a": ["u1", [ALIGN + 1], ALIGN]}, meta=meta)
  assert rayw.load_cached(path, key) is None


def _valid_scene_file(tmp_path: Path) -> tuple[Path, rayw.CacheKey, dict[str, np.ndarray], dict[str, Json]]:
  """Builds a small valid Scene, writes it with a fresh CacheKey, and returns its path, key, raw
  arrays and header."""
  import raywarp as rw

  source = tmp_path / "src.usda"
  source.write_text("x")
  key = _key(source)
  b = rw.SceneBuilder()
  tex = b.add_texture(np.full((2, 2, 4), 128, np.uint8))
  mat = b.add_material(
    rw.Material(base_color=(0.5, 0.5, 0.5), textures=((rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(tex)),))
  )
  mesh = b.add_mesh(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32), np.array([[0, 1, 2]], np.int32))
  b.add_instance("mesh", mesh=mesh, material=mat, path="/M")
  rayw.record(b.meta, key, [str(source)], since_ns=_LATER)
  path = tmp_path / "valid.rayw"
  b.build(path)
  arrays, header = rayw.load(path)
  return path, key, {k: np.array(v, copy=True) for k, v in arrays.items()}, header


@pytest.mark.parametrize(
  "corrupt",
  [
    lambda a: a.pop("instances.mesh"),
    lambda a: a.__setitem__("instances.mesh", a["instances.mesh"].astype(np.int64)),
    lambda a: a.__setitem__("instances.size", np.zeros((1, 2), np.float32)),
    lambda a: a.__setitem__("instances.mesh", np.array([0, 0], np.int32)),
    lambda a: a.__setitem__("instances.mesh", np.array([99], np.int32)),
    lambda a: a.__setitem__("meshes.vert_adr", np.array([99], np.int32)),
    lambda a: a.__setitem__("meshes.tri_adr", np.array([-1], np.int32)),
    lambda a: a.__setitem__("images.offset", np.array([1 << 30], np.int64)),
    lambda a: a.__setitem__("instances.paths.offsets", np.array([2, 1], np.int64)),
    lambda a: a.__setitem__("instances.paths.offsets", np.array([0, 9999], np.int64)),
  ],
  ids=[
    "missing-col",
    "bad-dtype",
    "bad-trailing-shape",
    "row-count-mismatch",
    "fk-instances-mesh",
    "range-meshes-vert-adr",
    "range-meshes-tri-adr",
    "range-images-offset",
    "string-offsets-non-monotonic",
    "string-offsets-oob",
  ],
)
def test_corrupt_scene_tables_are_rejected(tmp_path: Path, corrupt: object) -> None:
  """Schema, string-table, row-count and foreign-key corruptions raise ValueError in `Scene.load`
  and cleanly return None in `Scene.load_cached`."""
  from raywarp.scene.model.scene import Scene

  path, key, arrays, header = _valid_scene_file(tmp_path)
  assert Scene.load_cached(path, key) is not None
  assert callable(corrupt)
  corrupt(arrays)
  bad = tmp_path / "bad.rayw"
  _save(bad, arrays, {"report": header["report"], "meta": header["meta"]})
  with pytest.raises(ValueError):
    Scene.load(bad)
  assert Scene.load_cached(bad, key) is None
