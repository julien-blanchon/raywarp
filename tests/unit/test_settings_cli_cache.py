"""Settings values, command line arguments, and the files of the caches."""

from __future__ import annotations

import argparse
import hashlib
import math
import os
import types
from fractions import Fraction
from pathlib import Path
from typing import Literal, cast

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp._base.arguments import check_numbers
from raywarp.cache import paths, prune, store
from raywarp.cli import convert, prepare, record
from raywarp.core.pipeline.platform import bake_cache
from raywarp.core.pipeline.textures.formats import TextureStorage
from raywarp.settings import GI, Atmosphere, OpenPBR, Post
from raywarp.settings.fields import is_numbers, is_rgb


def _touch(path: Path, size: int, used: float) -> Path:
  path.parent.mkdir(parents=True, exist_ok=True)
  path.write_bytes(b"a" * size)
  os.utime(path, (used, used))
  return path


def test_prune_skips_live_tmp_files(tmp_path: Path) -> None:
  """`prune` skips `.tmp-<host>-<pid>-<token>` files of concurrent writers."""
  old_bake = _touch(tmp_path / "bakes" / "old.npz", 100, 10.0)
  live_bake_tmp = _touch(tmp_path / "bakes" / "live.npz.tmp-host123-42-abcdef012345", 500, 1.0)
  live_rayw_tmp = _touch(tmp_path / "scene.rayw.tmp-host123-42-abcdef012345", 500, 1.0)

  done = prune.prune(0, tmp_path)
  assert (done.removed, done.freed, done.kept) == (1, 100, 0)
  assert not old_bake.exists()
  assert live_bake_tmp.exists() and live_rayw_tmp.exists()


@pytest.mark.parametrize("pid", [0, -1])
def test_no_process_has_a_pid_below_one(pid: int) -> None:
  """A temporary file named after pid 0 or less has no live writer (`os.kill` would accept both)."""
  assert not paths._pid_alive(pid)


def test_prune_skips_symlinks_and_only_credits_successful_deletions(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Symlinks are never followed or deleted; failed deletions are not credited to `freed`."""
  outside = tmp_path / "outside"
  outside_file = _touch(outside / "secret.bin", 256, 1.0)

  cache_root = tmp_path / "cache"
  (cache_root / "bakes").mkdir(parents=True)
  file_link = cache_root / "bakes" / "link.npz"
  file_link.symlink_to(outside_file)

  blocked = _touch(cache_root / "bakes" / "blocked.npz", 100, 10.0)
  ok_file = _touch(cache_root / "bakes" / "ok.npz", 100, 20.0)

  real_unlink = Path.unlink

  def flaky_unlink(self: Path, missing_ok: bool = False) -> None:
    if self == blocked:
      raise PermissionError("read-only")
    real_unlink(self, missing_ok=missing_ok)

  monkeypatch.setattr(Path, "unlink", flaky_unlink)

  done = prune.prune(0, cache_root)
  assert done.removed == 1 and done.freed == 100 and done.kept == 100
  assert blocked.exists() and not ok_file.exists()
  assert file_link.is_symlink() and outside_file.exists()


def test_write_atomic_suppresses_unlink_oserror_and_cleans_stale_lazily(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  """`write_atomic` runs `remove_stale` lazily per dir and suppresses `finally` unlink errors."""
  monkeypatch.setattr(paths, "_CLEANED_DIRS", set())
  calls: list[Path] = []
  monkeypatch.setattr(paths, "remove_stale", lambda p: calls.append(Path(p)) or [])

  d = tmp_path / "cache"
  paths.write_atomic(d / "a.bin", lambda f: f.write(b"1"), "test a")
  paths.write_atomic(d / "b.bin", lambda f: f.write(b"2"), "test b")
  paths.write_atomic(d / "c.bin", lambda f: f.write(b"3"), "test c")
  assert len(calls) == 1

  # Even if `unlink` fails in `finally` after a failed write, `write_atomic` warns cleanly.
  real_unlink = Path.unlink

  def failing_unlink(self: Path, missing_ok: bool = False) -> None:
    if ".tmp-" in self.name:
      raise PermissionError("cannot unlink")
    real_unlink(self, missing_ok=missing_ok)

  def failing_write(_f: object) -> None:
    raise OSError("disk full")

  monkeypatch.setattr(Path, "unlink", failing_unlink)
  with pytest.warns(RuntimeWarning, match="broken item not written"):
    paths.write_atomic(d / "bad.bin", failing_write, "broken item")


def test_openpbr_layers_rejects_int_and_float_zero() -> None:
  """`OpenPBR(layers=...)` strictly separates bool from int/float choices."""
  np_false = np.array(False, dtype=np.bool_)[()]
  np_true = np.array(True, dtype=np.bool_)[()]
  assert OpenPBR(layers="auto").layers == "auto"
  assert OpenPBR(layers=False).layers is False
  assert OpenPBR(layers=cast("Literal[False]", np_false)).layers is False

  for bad in (0, 0.0, 1, True, np.int64(0), np_true, "off"):
    with pytest.raises(ValueError, match=r"openpbr\.layers"):
      OpenPBR(layers=bad)  # type: ignore[arg-type]


def test_bytes_and_strings_rejected_in_rgb_numbers_and_check_numbers() -> None:
  """`bytes`, `bytearray`, `str` are rejected; 0-d ndarray is handled in `check_numbers`."""
  np_true = np.array(True, dtype=np.bool_)[()]
  for bad_color in (b"\x00\x00\x01", bytearray(b"\x00\x00\x01"), "010", [np_true, 0.0, 0.0]):
    assert not is_rgb(bad_color)
    with pytest.raises(ValueError, match=r"atmosphere\.color"):
      Atmosphere(color=bad_color)  # type: ignore[arg-type]

  for bad_seq in ("", "abc", b"", b"\x01\x02", bytearray(b"\x01")):
    assert not is_numbers(bad_seq)
    with pytest.raises(ValueError, match="finite numbers"):
      check_numbers("v", bad_seq)  # type: ignore[arg-type]

  assert check_numbers("scalar0d", cast("float", np.array(1.5))) == (1.5,)
  with pytest.raises(ValueError, match="finite numbers"):
    check_numbers("bool0d", cast("float", np.array(True)))


def test_validate_normalizes_reals_texture_storage_accepts_np_int_and_gi_bounds_strict() -> None:
  """Foreign reals normalize to float; `TextureStorage` takes `np.int64`; `GI.bounds` is strict."""
  f32_half = np.array(0.5, dtype=np.float32)[()]
  f64_quarter = np.array(0.25, dtype=np.float64)[()]
  np_true = np.array(True, dtype=np.bool_)[()]
  p = Post(bloom_strength=cast("float", f32_half), bloom_threshold=cast("float", Fraction(3, 2)))
  assert type(p.bloom_strength) is float and p.bloom_strength == 0.5
  assert type(p.bloom_threshold) is float and p.bloom_threshold == 1.5
  p64 = Post(bloom_strength=cast("float", f64_quarter))
  assert type(p64.bloom_strength) is float and p64.bloom_strength == 0.25

  ts = TextureStorage(max_size=cast("int", np.int64(512)))
  assert type(ts.max_size) is int and ts.max_size == 512
  with pytest.raises(ValueError, match=r"TextureStorage\.max_size"):
    TextureStorage(max_size=cast("int", np_true))

  assert GI(bounds=((0, 0, 0), (1, 2, 3))).bounds == ((0.0, 0.0, 0.0), (1.0, 2.0, 3.0))
  for bad_bounds in (
    ((False, 0, 0), (True, 1, 1)),
    (("0", "0", "0"), ("1", "1", "1")),
    (b"\x00\x00\x00", b"\x01\x01\x01"),
  ):
    with pytest.raises(ValueError, match=r"gi\.bounds"):
      GI(bounds=bad_bounds)  # type: ignore[arg-type]


def test_cli_record_convert_prepare_validation() -> None:
  """CLI validates `--orbit`, `--scale`/`--normalize`, USD flags, `--threads`, and `.RAYW`."""
  # record: --orbit must be finite, and `record` defers `import numpy as np` out of module globals.
  assert "np" not in vars(record)
  for bad_orbit in (float("nan"), float("inf"), float("-inf")):
    with pytest.raises(SystemExit, match="--orbit"):
      record.run(
        argparse.Namespace(
          scene=Path("s.rayw"),
          out=Path("o.mp4"),
          frames=10,
          fps=30,
          size=(64, 64),
          worlds=1,
          orbit=bad_orbit,
          settings="balanced",
          backend="auto",
          device="cpu",
        )
      )

  # convert: --scale / --normalize validation and USD rejection.
  for bad_scale in (0.0, -1.0, float("nan"), float("inf")):
    with pytest.raises(SystemExit, match="--scale"):
      convert.run(argparse.Namespace(source=Path("a.glb"), out=Path("a.xml"), scale=bad_scale, normalize=None))
  for bad_norm in (0.0, -0.5, float("nan"), float("inf")):
    with pytest.raises(SystemExit, match="--normalize"):
      convert.run(argparse.Namespace(source=Path("a.glb"), out=Path("a.xml"), scale=1.0, normalize=bad_norm))
  with pytest.raises(SystemExit, match="MJCF"):
    convert.run(argparse.Namespace(source=Path("a.glb"), out=Path("a.usdc"), scale=2.0, normalize=None))
  with pytest.raises(SystemExit, match="MJCF"):
    convert.run(argparse.Namespace(source=Path("a.glb"), out=Path("a.usdc"), scale=1.0, normalize=0.5))

  # prepare: --threads >= 1 and case-insensitive `.rayw` suffix.
  with pytest.raises(SystemExit, match="--threads"):
    prepare.run(argparse.Namespace(source=Path("a.usd"), out=Path("a.rayw"), threads=0))
  with pytest.raises(SystemExit, match=r"\.rayw"):
    prepare.run(argparse.Namespace(source=Path("a.usd"), out=Path("a.txt"), threads=None))


def test_dependency_on_another_drive_stays_absolute(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """`Dependency.to_json` where no relative path exists (Windows drives)."""
  from raywarp.scene.model import rayw

  dep = rayw.Dependency(path="/other/file.png", mtime_ns=123, size=45, inode=6, ctime_ns=7)

  def _cross_drive(*_args: object, **_kwargs: object) -> str:
    raise ValueError("path is on mount 'D:', start on mount 'C:'")

  monkeypatch.setattr(os.path, "relpath", _cross_drive)
  assert dep.to_json(tmp_path) == ["/other/file.png", 123, 45, 6, 7]


def test_video_protocol_write_exact_and_validation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  """Write_exact loops over short writes; Encoding and recorder validate numeric bounds."""
  from raywarp.video import protocol
  from raywarp.video.encoders import Encoding
  from raywarp.video.recorder import recorder

  chunks: list[bytes] = []

  def short_write(_fd: int, buf: memoryview) -> int:
    take = min(3, len(buf))
    chunks.append(bytes(buf[:take]))
    return take

  monkeypatch.setattr(os, "write", short_write)
  payload = b"abcdefghij"
  protocol.write_exact(1, payload)
  assert b"".join(chunks) == payload
  assert len(chunks) == 4

  for bad_bpp in (0.0, -0.1, float("nan"), float("inf")):
    with pytest.raises(ValueError, match="bits_per_pixel"):
      Encoding(bits_per_pixel=bad_bpp)
  for bad_gop in (0.0, -1.0, float("nan"), float("inf")):
    with pytest.raises(ValueError, match="gop_seconds"):
      Encoding(gop_seconds=bad_gop)

  with pytest.raises(ValueError, match="nworld"):
    recorder(tmp_path / "a.mp4", (0, 1, 16, 16), device="cpu")
  with pytest.raises(ValueError, match="ncam"):
    recorder(tmp_path / "a.mp4", (1, 0, 16, 16), device="cpu")
  with pytest.raises(ValueError, match="depth"):
    recorder(tmp_path / "a.mp4", (1, 1, 16, 16), depth=0, device="cpu")


def test_render_settings_hdr_crlf_weld_large_coords_and_cache_cli_nan(tmp_path: Path) -> None:
  """`replace` order, HDR files with CRLF, welding far from the origin, NaN and inf cache sizes."""
  from raywarp.cli import cache as cli_cache
  from raywarp.scene.images import hdr
  from raywarp.scene.model.geometry import weld

  # 1. RenderSettings.replace preserves explicit dotted overrides over group mappings.
  s = rw.RenderSettings().replace({"shadows": {"samples": 4, "max_casters": 2}, "shadows.samples": 8})
  assert s.shadows.samples == 8
  assert s.shadows.max_casters == 2

  s2 = rw.RenderSettings().replace({"shadows.samples": 8}, shadows={"samples": 4, "max_casters": 3})
  assert s2.shadows.samples == 8
  assert s2.shadows.max_casters == 3

  # 2. HDR parser supports CRLF line endings.
  rgbe = bytes([128, 64, 32, 129, 255, 0, 0, 128])
  crlf_hdr = b"#?RADIANCE\r\nFORMAT=32-bit_rle_rgbe\r\n\r\n-Y 1 +X 2\r\n" + rgbe
  hdr_path = tmp_path / "crlf.hdr"
  hdr_path.write_bytes(crlf_hdr)
  assert hdr.size(str(hdr_path)) == (1, 2)
  pixels = hdr.read_hdr(hdr_path)
  assert pixels.shape == (1, 2, 3) and np.all(np.isfinite(pixels))

  # 3. weld subtracts origin before quantizing so far-from-origin coordinates do not overflow.
  pts = np.array(
    [
      [1e14, 1e14, 1e14],
      [1e14 + 1e-9, 1e14, 1e14],
      [1e14 + 1.0, 1e14, 1e14],
    ],
    dtype=np.float64,
  )
  first, inverse = weld(pts)
  assert len(first) == 2
  assert inverse[0] == inverse[1] and inverse[0] != inverse[2]

  # 4. CLI cache prune rejects NaN and Inf --max-gb.
  for bad in (float("nan"), float("inf"), float("-inf"), -1.0):
    args = argparse.Namespace(action="prune", root=tmp_path, max_gb=bad)
    with pytest.raises(SystemExit, match="finite"):
      cli_cache.run(args)
  assert math.isfinite(0.0)


def test_cli_record_passes_nworld_to_load(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
  """Raywarp record forwards --worlds as nworld= to viewer.scenes.load."""
  from raywarp.cli import record as cli_record
  from raywarp.viewer import scenes as viewer_scenes

  seen: list[int] = []

  def fake_load(entry: object, device: object, *, nworld: int = 1) -> object:
    del entry, device
    seen.append(nworld)
    raise RuntimeError("stop-after-load")

  monkeypatch.setattr(viewer_scenes, "load", fake_load)
  scene_file = tmp_path / "model.xml"
  scene_file.write_text("<mujoco/>")
  args = argparse.Namespace(
    scene=scene_file,
    out=tmp_path / "out.mp4",
    frames=2,
    fps=10,
    size=(16, 16),
    worlds=4,
    orbit=360.0,
    settings="fast",
    backend="x264",
    device="cpu",
  )
  with pytest.raises(RuntimeError, match="stop-after-load"):
    cli_record.run(args)
  assert seen == [4]


def test_nvenc_encoder_close_aborts_muxers_on_exception(monkeypatch: pytest.MonkeyPatch) -> None:
  from raywarp.video import encoders

  aborted: list[object] = []
  monkeypatch.setattr(encoders, "_abort_all", lambda muxers: aborted.append(list(muxers)))

  class _BoomSession:
    def EndEncode(self) -> bytes:
      raise RuntimeError("nvenc flush failed")

  enc = object.__new__(encoders.NvencEncoder)
  enc.sessions = [_BoomSession()]
  enc.muxers = [types.SimpleNamespace(proc=None)]  # type: ignore[assignment]
  with pytest.raises(RuntimeError, match="nvenc flush failed"):
    enc.close()
  assert len(aborted) == 1 and len(aborted[0]) == 1  # type: ignore[arg-type]
  assert enc.sessions == []


def test_store_listing_redownloads_stale_files_json(tmp_path: Path) -> None:
  remote = tmp_path / "remote"
  local = tmp_path / "local"
  remote.mkdir()
  local.mkdir()
  (remote / "a.bin").write_bytes(b"hello")
  valid_bytes = store.Listing.of(remote)
  expected_sha = hashlib.sha256(valid_bytes).hexdigest()
  (remote / store.FILES).write_bytes(valid_bytes)

  # Pre-populate a stale local files.json with mismatched sha256.
  (local / store.FILES).write_bytes(b'{"files": {"stale": ["00", 1]}}')
  lst = store.listing(local, remote.as_uri(), expected_sha)
  assert "a.bin" in lst.files
  assert hashlib.sha256((local / store.FILES).read_bytes()).hexdigest() == expected_sha


def test_prune_deletes_mdl_conversions(tmp_path: Path) -> None:
  mdl = tmp_path / "mdl" / "a.npy"
  mdl.parent.mkdir(parents=True)
  mdl.write_bytes(b"1" * 100)
  os.utime(mdl, (1000.0, 1000.0))

  done = prune.prune(0, tmp_path)
  assert done.removed == 1
  assert not mdl.exists()


def test_bake_cache_narrow_packages_and_uint64_data_hashing() -> None:
  assert "raywarp.core" not in bake_cache.CODE_PACKAGES
  assert "raywarp.core.shade" in bake_cache.CODE_PACKAGES
  assert "raywarp.core.trace" in bake_cache.CODE_PACKAGES

  @wp.struct
  class _LinkAndHandleStruct:
    light_link: wp.array1d[wp.uint64]
    mesh_bvh_id: wp.array1d[wp.uint64]

  s1 = _LinkAndHandleStruct()
  s1.light_link = wp.array([0x1], dtype=wp.uint64, device="cpu")
  s1.mesh_bvh_id = wp.array([111], dtype=wp.uint64, device="cpu")

  s2 = _LinkAndHandleStruct()
  s2.light_link = wp.array([0x1], dtype=wp.uint64, device="cpu")
  s2.mesh_bvh_id = wp.array([999], dtype=wp.uint64, device="cpu")  # handle change must NOT change digest

  s3 = _LinkAndHandleStruct()
  s3.light_link = wp.array([0x3], dtype=wp.uint64, device="cpu")  # data mask change MUST change digest
  s3.mesh_bvh_id = wp.array([111], dtype=wp.uint64, device="cpu")

  d1 = bake_cache.Digest("t", None).struct(s1).hexdigest()
  d2 = bake_cache.Digest("t", None).struct(s2).hexdigest()
  d3 = bake_cache.Digest("t", None).struct(s3).hexdigest()
  assert d1 == d2
  assert d1 != d3
