"""The benchmark tool (`python -m benchmarks`) without a GPU, and the publish layout of the demos'
scenes (`tools/release/benchmark_scenes.py`)."""

from __future__ import annotations

import json
import shutil
from collections.abc import Mapping
from pathlib import Path

import numpy as np
import pytest

import raywarp as rw
from benchmarks import costs, matrix, measure, renderer, robots, scene, sequence, temporal
from benchmarks.__main__ import scene_files
from benchmarks.renderers import raywarp as ours
from examples.demos import _scenes
from raywarp.viewer.scenes import demo
from tools.release import benchmark_scenes


@pytest.mark.parametrize("name", scene.names())
def test_scene_is_complete(name: str) -> None:
  loaded = scene.load(name)
  assert loaded.original in loaded.files and loaded.files.keys() <= {"usd", "usd_batch", "mjcf", "blend"}
  first, second = loaded.views(2)
  assert first == loaded.view and 0.0 < np.linalg.norm(np.subtract(first.eye, second.eye)) < 0.3


@pytest.mark.parametrize("name", renderer.names())
def test_renderer_lists_its_modes(name: str) -> None:
  assert renderer.modes(name)


def test_costs_turns_off_what_the_scene_uses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  """Both parts, on a CPU scene in place of the benchmark's."""
  b = rw.SceneBuilder()
  b.add_instance("box", size=(1.0, 1.0, 0.1), color=(0.8, 0.2, 0.1, 1.0))
  b.add_light(rw.Light.point((0.5, 0.0, 1.5), intensity=20.0))
  b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
  source = ours.Source(rw.upload(b.build(), "cpu"), None, None, None)
  settings = rw.RenderSettings().replace({**rw.FAST, "gi.enabled": False, "performance.traversal": "software"})

  def small(job: measure.Job, source: ours.Source, changes: Mapping[str, object]) -> rw.Renderer:
    return rw.Renderer(source.gpu, nworld=job.worlds, resolution=(job.width, job.height), settings=settings.replace(changes))

  monkeypatch.setattr(ours, "upload", lambda _: source)
  monkeypatch.setattr(ours, "renderer", small)
  monkeypatch.setattr(measure, "frame_times", lambda *_: [2.0])
  job = measure.Job(scene.load("atelier"), costs.BASE, 2, 24, 16, tmp_path)
  for part in ("images", "times"):
    balanced, shadows = costs.rows(job, part)  # nothing else in this scene
    assert (balanced["variant"], shadows["variant"]) == ("balanced", "shadows")
    assert shadows["changes"] == {"shadows.enabled": False}


def test_image_change_reports_the_worst_view() -> None:
  base = np.zeros((2, 2, 2, 3), np.uint8)
  images = base.copy()
  images[1, 0, 0] = 255
  change = costs.image_change(images, base)
  assert change == {"mean_difference": 255 / 8, "changed": 1 / 8, "worst_view": 1 / 4}


def test_matrix_reports_what_grows_too_fast_and_what_got_slower(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
  def row(commit: str, worlds: int, side: int, ms: float) -> str:
    cell = {"worlds": worlds, "size": [side, side], "upscaled": False, "cameras": 1, "more_outputs": False}
    return json.dumps({"scene": "atelier", "commit": commit, "memory_mb": 100, "ms": ms} | cell) + "\n"

  rows = [row("old", 1, 512, 1.0), row("new", 1, 512, 1.0), row("old", 64, 512, 64.0), row("new", 64, 512, 128.0)]
  (tmp_path / "matrix.jsonl").write_text("".join(rows))
  slower = matrix.report(tmp_path, "new", "old")
  assert slower == ["atelier 64 512x512: 64.0 ms -> 128.0"]
  assert "2.00x  atelier, 512x512: 1 to 64 worlds" in capsys.readouterr().out


def test_robots_report_shows_the_newest_rows_and_the_peak(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
  row = {"scene": "franka", "gpu": "g", "commit": "new", "mode": "fast", "size": [128, 128], "work": "direct light"}
  timed = [{"worlds": n, "ms": ms, "step_ms": 2 * ms, "memory_mb": 1024} for n, ms in ((64, 9.0), (64, 1.0), (512, 4.0))]
  lines = [json.dumps(row | cell) for cell in (*timed, {"worlds": 4096, "error": "failed to allocate"})]
  (tmp_path / "robots.jsonl").write_text("\n".join(lines))
  robots.report(tmp_path / "robots.jsonl", "new")
  out = capsys.readouterr().out
  assert "| franka | fast | 128x128 | 64 | 64,000 | 32,000 | 1.00 | 2.00 | 1.0 GB |" in out
  assert "| 512 | 128,000 (peak) | 64,000 |" in out and "failed to allocate" in out and "- fast: direct light" in out


def test_change_error_ignores_motion_and_sees_a_spark() -> None:
  scenery = np.random.default_rng(0).integers(0, 255, (16, 24, 3), np.uint8)
  frames = np.stack([scenery[:, 0:16], scenery[:, 2:18], scenery[:, 4:20]])  # the camera pans by 2 pixels
  motion = np.zeros((3, 16, 16, 2), np.float32)
  motion[..., 0] = 2.0
  known = np.ones((3, 16, 16), bool)
  known[..., 14:] = False  # new at the right edge
  truth = temporal.Truth(frames, motion, known)
  assert np.nanmax(temporal.change_errors(frames, truth)) < 0.1
  sparked = frames.copy()
  sparked[2, 5, 5] = 255 - sparked[2, 5, 5] // 2
  errors = temporal.change_errors(sparked, truth)
  assert np.argwhere(errors > 1.0).tolist() == [[1, 5, 5]]
  assert np.isnan(errors[:, :, 14:]).all()


def test_video_enlarges_the_place_that_differs_most() -> None:
  truth = np.zeros((2, 512, 512, 3), np.uint8)
  frames = truth.copy()
  frames[1, 140, 300] = 255  # in the window from (128, 256)
  video = temporal.beside(frames, truth)
  assert video.shape == (2, 1024, 1024, 3)
  assert np.argwhere(video[1, 512:, :, 0]).min(0).tolist() == [4 * (140 - 128), 4 * (300 - 256)]


def test_matrix_lists_the_scene_files_of_the_full_tier(tmp_path: Path) -> None:
  table = tmp_path / "all.tsv"
  table.write_text("# name\tgroup\ttier\tpath\na\town\tcore\t/a.usda\nb\ttest\tfull\ttests/b.usda\nc\tlarge\tfull\t/c.usd\n")
  assert scene_files(table) == {"b": str(Path(__file__).parents[2] / "tests/b.usda"), "c": "/c.usd"}


def test_films_start_together_and_return_to_contact() -> None:
  details = scene.load("details")
  films = sequence.films(details, details.view)
  assert set(films) == {"still", "pan", "orbit", "moving", "reset", "contact", "lamp switched", "lamp moved"}
  assert all(len(film) == sequence.FRAMES for film in films.values())
  assert all(film[0] == sequence.Pose(details.view) for name, film in films.items() if name != "reset")
  assert films["contact"][-1].lifted == 0.0
  assert max(pose.lifted for pose in films["contact"]) == 1.0


def test_motion_turns_about_its_pivot_and_moves() -> None:
  motion = scene.Motion(pivot=(1.0, 0.0, 0.0), turn=90.0, move=(0.0, 0.0, 2.0))
  np.testing.assert_allclose(motion.transform(1.0) @ np.array((2.0, 0.0, 0.0, 1.0)), (1.0, 1.0, 2.0, 1.0), atol=1e-12)
  np.testing.assert_allclose(motion.transform(0.0), np.eye(4))


def test_view_looks_at_its_target() -> None:
  view = scene.View((1.0, 2.0, 3.0), (4.0, 0.0, 1.0), 45.0)
  forward = np.subtract(view.target, view.eye)
  np.testing.assert_allclose(-view.axes()[:, 2], forward / np.linalg.norm(forward), atol=1e-12)
  x, y, z, w = view.quaternion()
  backward = (2 * (x * z + y * w), 2 * (y * z - x * w), 1 - 2 * (x * x + y * y))
  np.testing.assert_allclose(backward, view.axes()[:, 2], atol=1e-12)


def test_frame_times_wait_for_the_gpu(monkeypatch: pytest.MonkeyPatch) -> None:
  calls: list[str] = []
  monkeypatch.setattr(measure, "INTERVAL_S", 0.0)
  loaded = measure.Loaded(lambda: calls.append("render"), lambda: calls.append("sync"), lambda: np.zeros(0), ())
  assert len(measure.frame_times(loaded)) == measure.INTERVALS
  assert calls[-4:] == ["render", "render", "render", "sync"]


def test_demo_scenes_download_from_the_published_layout(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  source, remote = tmp_path / "source", tmp_path / "remote"
  source.mkdir()
  demo().save(source / "showcase.rayw")
  shutil.copy(source / "showcase.rayw", source / "sponza.rayw")
  (source / "franka.tar").write_bytes(b"")
  view = [[2.0, -3.0, 1.5], [0.0, 0.0, 0.5], 50.0]
  (source / _scenes.CAMERAS).write_text(json.dumps(dict.fromkeys(_scenes.FILES, view)))
  published = benchmark_scenes.layout(source, remote)
  assert (published / "showcase.rayw.xz").is_file()
  monkeypatch.setenv(_scenes.URL_ENV, f"file://{remote}")
  monkeypatch.setenv("RAYWARP_CACHE_DIR", str(tmp_path / "cache"))
  path, (_, _, fovy) = _scenes.scene_file("showcase")
  assert path.read_bytes() == (source / "showcase.rayw").read_bytes() and fovy == 50.0


def test_layout_refuses_missing_files(tmp_path: Path) -> None:
  with pytest.raises(SystemExit, match="missing scene files"):
    benchmark_scenes.layout(tmp_path, tmp_path / "out")
