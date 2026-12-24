"""`raywarp` (`raywarp.cli`): the parser, and each subcommand on the CPU with fakes where a GPU,
an encoder or an extra would be needed."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pytest
import warp as wp

from raywarp import cli
from raywarp.cache import prune
from raywarp.cache.paths import cache_dir
from raywarp.cli import convert, record, warmup
from raywarp.core.build import programs


def test_every_command_parses() -> None:
  p = cli.parser()
  assert p.parse_args(["view", "a.usd", "--port", "0"]).run.__module__ == "raywarp.viewer.command"
  args = p.parse_args(["record", "s.rayw", "o.mp4", "--size", "64x32", "--worlds", "4", "--settings", "fast"])
  assert args.size == (64, 32) and args.worlds == 4 and args.run is record.run
  assert p.parse_args(["convert", "a.glb", "a.xml", "--normalize", "0.3"]).normalize == 0.3
  assert p.parse_args(["warmup"]).device == "cuda:0" and p.parse_args(["warmup"]).run is warmup.run
  assert p.parse_args(["cache", "prune", "--max-gb", "2"]).max_gb == 2.0
  assert p.parse_args(["prepare", "a.usd", "-o", "b.rayw"]).out == Path("b.rayw")
  for bad in (
    ["warm"],
    ["kernels", "info"],
    ["warmup", "--rich"],
    ["explain"],
    ["record", "s", "o", "--size", "0x3"],
    ["cache", "prune"],
  ):
    with pytest.raises(SystemExit):
      p.parse_args(bad)


def test_cache_info_and_prune(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
  (tmp_path / "bakes").mkdir()
  (tmp_path / "bakes" / "old.npz").write_bytes(b"x" * 4096)
  (tmp_path / "kernels").mkdir()
  (tmp_path / "kernels" / "k").write_bytes(b"k" * 100)
  (tmp_path / "scene.rayw").write_bytes(b"s" * 10)
  assert prune.sizes(tmp_path) == {"bakes": 4096, "kernels": 100, "rayw": 10}
  assert cli.main(["cache", "info", "--root", str(tmp_path)]) == 0
  assert "bakes" in capsys.readouterr().out
  assert cli.main(["cache", "prune", "--root", str(tmp_path), "--max-gb", "0"]) == 0
  assert "removed 2 entries" in capsys.readouterr().out
  assert not (tmp_path / "bakes" / "old.npz").exists() and (tmp_path / "kernels" / "k").exists()  # the store stays


def test_warmup_compiles_every_program_once_and_again_after_an_edit(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
  loaded: list[str] = []

  def force_load(*, modules: list[wp.Module], **_options: object) -> None:
    for module in modules:
      loaded.append(module.name)
      (tmp_path / "warp" / module.get_module_identifier()).mkdir(parents=True, exist_ok=True)

  def warmup_loads() -> list[str]:
    loaded.clear()
    assert cli.main(["warmup", "--device", "cpu"]) == 0
    return sorted(loaded)

  wp.init()  # it sets the cache folder: started later, it would undo the one below
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "raywarp"))
  monkeypatch.setattr(wp.config, "kernel_cache_dir", str(tmp_path / "warp"))
  monkeypatch.setattr(programs, "warp_modules", lambda: [wp.Module("one", None), wp.Module("two", None)])
  monkeypatch.setattr(wp, "force_load", force_load)
  assert warmup_loads() == ["one", "two"] and "2 programs ready" in capsys.readouterr().out
  assert warmup_loads() == [] and "every program is ready" in capsys.readouterr().out
  next((tmp_path / "warp").iterdir()).rmdir()  # a cleared cache
  assert warmup_loads() == ["one", "two"] and warmup_loads() == []
  monkeypatch.setattr(warmup, "code_version", lambda _package: "edited")
  assert warmup_loads() == ["one", "two"]
  monkeypatch.setattr(wp, "get_cuda_device_count", lambda: 0)
  with pytest.raises(SystemExit, match="no CUDA GPU is available"):
    cli.main(["warmup", "--device", "cuda:0"])


def test_info_on_a_cpu_machine(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]) -> None:
  monkeypatch.setattr(wp, "get_cuda_device_count", lambda: 0)
  assert cli.main(["info"]) == 0
  out = capsys.readouterr().out
  assert "CPU (no CUDA device)" in out
  assert f"raywarp cache  {cache_dir()}" in out and f"warp cache     {wp.config.kernel_cache_dir}" in out


@pytest.mark.parametrize("command", [["view"], ["record", "a.usd", "a.mp4"], ["profile", "a.usd"]])
def test_without_a_gpu_a_command_names_the_cpu_option(command: list[str], monkeypatch: pytest.MonkeyPatch) -> None:
  monkeypatch.setattr(wp, "get_cuda_device_count", lambda: 0)
  with pytest.raises(SystemExit, match=r"no CUDA GPU is available \(use --device cpu\)"):
    cli.main(command)


def test_convert_writes_mjcf_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  calls: list[tuple[str, ...]] = []
  pytest.importorskip("pygltflib", reason="needs pygltflib")
  from raywarp.integrations.mujoco import from_gltf as to_mjcf

  monkeypatch.setattr(to_mjcf, "convert", lambda src, d, name, s, n: calls.append((src.name, name, str(s), str(n))) or d)
  assert cli.main(["convert", "a.gltf", str(tmp_path / "robot.xml"), "--scale", "2"]) == 0
  assert calls == [("a.gltf", "robot", "2.0", "None")]
  with pytest.raises(SystemExit, match=r"write \.xml"):
    convert.run(argparse.Namespace(source=Path("a.glb"), out=Path("a.usdc"), scale=1.0, normalize=None))
  with pytest.raises(SystemExit, match="not a glTF"):
    convert.run(argparse.Namespace(source=Path("a.usd"), out=Path("a.xml"), scale=1.0, normalize=None))


def test_orbit_turns_the_eye_about_the_target() -> None:
  view = ((2.0, 0.0, 1.0), (0.0, 0.0, 1.0), 45.0)
  start, half = record.orbit(view, 0.0), record.orbit(view, 180.0)
  np.testing.assert_allclose(start[:3], [2.0, 0.0, 1.0], atol=1e-6)
  np.testing.assert_allclose(half[:3], [-2.0, 0.0, 1.0], atol=1e-6)


def test_record_renders_and_writes_each_frame(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """`record` on the CPU with fake scene loading, renderer and recorder: one pose, render and write
  per frame, a mosaic for several worlds."""
  import raywarp as rw
  import raywarp.video
  from raywarp.viewer import scenes

  seen: dict[str, object] = {"poses": [], "writes": 0}

  class FakeRenderer:
    def __init__(
      self, gpu: object, *, nworld: int, cameras: list[rw.CameraSpec], resolution: tuple[int, int], settings: object
    ) -> None:
      seen["renderer"] = (nworld, resolution, cameras[0].fovy)
      self.camera_pose = self
      self.outputs = argparse.Namespace(rgb=wp.zeros((nworld, 1, resolution[1], resolution[0]), dtype=wp.vec4ub, device="cpu"))

    def assign(self, pose: np.ndarray) -> None:
      seen["poses"].append(pose.shape)  # pyrefly: ignore[missing-attribute]

    def render(self, sim: object) -> None:
      del sim

    def close(self) -> None:
      seen["closed"] = True

  class FakeRecorder:
    stats = "stats"

    def __enter__(self) -> FakeRecorder:
      return self

    def __exit__(self, *exc: object) -> None:
      del exc

    def write(self, rgb: object) -> None:
      seen["writes"] = int(seen["writes"]) + 1  # pyrefly: ignore[bad-argument-type]

  def fake_recorder(path: Path, shape: tuple[int, int, int, int], **kw: object) -> FakeRecorder:
    seen["recorder"] = (shape, kw["layout"], kw["fps"])
    return FakeRecorder()

  loaded = scenes.Loaded(scenes.Entry("x", "x", "files"), None, None, ((2.0, 0.0, 1.0), (0.0, 0.0, 1.0), 40.0), 1.0)  # pyrefly: ignore[bad-argument-type]
  monkeypatch.setattr(scenes, "file_entry", lambda path: loaded.entry)
  monkeypatch.setattr(scenes, "load", lambda entry, device, *, nworld=1: loaded)
  monkeypatch.setattr(rw, "Renderer", FakeRenderer)
  monkeypatch.setattr(raywarp.video, "recorder", fake_recorder)
  assert (
    cli.main(
      ["record", "s.rayw", str(tmp_path / "o.mp4"), "--frames", "3", "--worlds", "2", "--size", "64x32", "--device", "cpu"]
    )
    == 0
  )
  assert seen["renderer"] == (2, (64, 32), 40.0) and seen["recorder"] == ((2, 1, 32, 64), "mosaic", 30)
  assert seen["poses"] == [(2, 1, 7)] * 3 and seen["writes"] == 3 and seen["closed"]


def test_record_validates_fps_and_closes_renderer_on_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """`record` rejects `--fps < 1` and closes the renderer even when recording raises mid-run."""
  import raywarp as rw
  import raywarp.video
  from raywarp.viewer import scenes

  with pytest.raises(SystemExit, match="--fps"):
    cli.main(["record", "s.rayw", str(tmp_path / "o.mp4"), "--fps", "0", "--device", "cpu"])
  with pytest.raises(SystemExit, match="--fps"):
    cli.main(["record", "s.rayw", str(tmp_path / "o.mp4"), "--fps", "-5", "--device", "cpu"])

  closed = False

  class FakeRenderer:
    def __init__(
      self, gpu: object, *, nworld: int, cameras: list[rw.CameraSpec], resolution: tuple[int, int], settings: object
    ) -> None:
      del gpu, cameras, settings
      self.camera_pose = self
      self.outputs = argparse.Namespace(rgb=wp.zeros((nworld, 1, resolution[1], resolution[0]), dtype=wp.vec4ub, device="cpu"))

    def assign(self, pose: np.ndarray) -> None:
      del pose

    def render(self, sim: object) -> None:
      del sim
      raise RuntimeError("render boom")

    def close(self) -> None:
      nonlocal closed
      closed = True

  class FakeRecorder:
    stats = "stats"

    def __enter__(self) -> FakeRecorder:
      return self

    def __exit__(self, *exc: object) -> None:
      del exc

    def write(self, rgb: object) -> None:
      del rgb

  loaded = scenes.Loaded(scenes.Entry("x", "x", "files"), None, None, ((2.0, 0.0, 1.0), (0.0, 0.0, 1.0), 40.0), 1.0)  # pyrefly: ignore[bad-argument-type]
  monkeypatch.setattr(scenes, "file_entry", lambda path: loaded.entry)
  monkeypatch.setattr(scenes, "load", lambda entry, device, *, nworld=1: loaded)
  monkeypatch.setattr(rw, "Renderer", FakeRenderer)
  monkeypatch.setattr(raywarp.video, "recorder", lambda *a, **kw: FakeRecorder())

  with pytest.raises(RuntimeError, match="render boom"):
    cli.main(["record", "s.rayw", str(tmp_path / "o.mp4"), "--frames", "2", "--size", "32x16", "--device", "cpu"])
  assert closed


def test_cli_record_codec_and_quality_settings_preset(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """`raywarp record` forwards `--codec {h264,hevc}` and `cli/common.py` supports
  `--settings quality`."""
  import raywarp as rw
  import raywarp.video
  from raywarp.cli import common
  from raywarp.viewer import scenes

  assert common.settings("quality") == rw.RenderSettings().replace(rw.QUALITY)

  captured: dict[str, object] = {}

  class FakeRenderer:
    def __init__(self, gpu, *, nworld, cameras, resolution, settings) -> None:
      del gpu, cameras
      captured["settings"] = settings
      self.camera_pose = self
      self.outputs = argparse.Namespace(rgb=wp.zeros((nworld, 1, resolution[1], resolution[0]), dtype=wp.vec4ub, device="cpu"))

    def assign(self, pose: np.ndarray) -> None:
      del pose

    def render(self, sim: object) -> None:
      del sim

    def close(self) -> None:
      pass

  class FakeRecorder:
    stats = "stats"

    def __enter__(self) -> FakeRecorder:
      return self

    def __exit__(self, *exc: object) -> None:
      del exc

    def write(self, rgb: object) -> None:
      del rgb

  def fake_recorder(*args: object, **kwargs: object) -> FakeRecorder:
    del args
    captured["codec"] = kwargs.get("codec")
    return FakeRecorder()

  loaded = scenes.Loaded(scenes.Entry("x", "x", "files"), None, None, ((2.0, 0.0, 1.0), (0.0, 0.0, 1.0), 40.0), 1.0)  # pyrefly: ignore[bad-argument-type]
  monkeypatch.setattr(scenes, "file_entry", lambda path: loaded.entry)
  monkeypatch.setattr(scenes, "load", lambda entry, device, *, nworld=1: loaded)
  monkeypatch.setattr(rw, "Renderer", FakeRenderer)
  monkeypatch.setattr(raywarp.video, "recorder", fake_recorder)

  assert (
    cli.main(
      [
        "record",
        "s.rayw",
        str(tmp_path / "o.mp4"),
        "--frames",
        "1",
        "--size",
        "32x16",
        "--device",
        "cpu",
        "--codec",
        "hevc",
        "--settings",
        "quality",
      ]
    )
    == 0
  )
  assert captured["codec"] == "hevc"
  settings = captured["settings"]
  assert isinstance(settings, rw.RenderSettings)
  assert settings.aa.mode == "taa"
