"""`tools/release/compile_wait.py`: which settings and values the release check tries."""

from __future__ import annotations

import raywarp as rw
from tools.release import compile_wait


def test_every_kind_of_setting_is_tried_with_its_other_values() -> None:
  tried: dict[str, list[object]] = {}
  for name, value in compile_wait.changes(rw.RenderSettings()):
    tried.setdefault(name, []).append(value)
  assert tried["shadows.enabled"] == [False]  # a bool
  assert tried["lighting.light_grid"] == [False, True]  # "auto" by default
  assert tried["shadows.translucent"] == ["off", "clear"]  # a Literal
  assert tried["reflections.shadows"] and tried["reflections.max_roughness"] == [0.0, 1.0, 0.25]
  assert tried["outputs.depth"] == [rw.settings.outputs.DepthOutput()]  # an output that is off
  assert rw.settings.outputs.ColorOutput(channels=3) in tried["outputs.rgb"]  # an output that is on
  assert None in tried["shadows.max_casters"]


def test_cases_cover_every_scene_and_preset() -> None:
  scenes = {(scene, preset) for scene, preset, change in compile_wait.cases() if change < 0}
  files = [p.name for p in compile_wait.SCENES.iterdir() if p.suffix in {".usda", ".xml"}]
  assert scenes == {(name, preset) for name in files for preset in compile_wait.PRESETS}


def test_a_case_waits_for_all_its_modules_even_when_another_case_compiled_them() -> None:
  def row(**modules: float) -> compile_wait.Row:
    return {"scene": "", "preset": "", "change": "", "modules": modules}

  refused: compile_wait.Row = {"scene": "", "preset": "", "change": "", "refused": "no"}
  assert compile_wait.waits([row(a=5.0, b=1.0), row(a=0.01, c=2.0), refused]) == [6.0, 7.0, 0.0]
