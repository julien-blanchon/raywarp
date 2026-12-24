"""`raywarp warmup` leaves nothing to compile for the README's first example."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

import pytest
import warp as wp
from conftest import REPO

from raywarp.core.build import programs

# Run beside the example: every program of raywarp that this process compiled.
_REPORT = """
from raywarp.core.trace.optix.context import MODULES
print("OptiX modules compiled:", MODULES["compiled"])
"""


@pytest.mark.slow  # compiles every program of raywarp on a machine that has none yet
@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_the_readme_example_compiles_nothing_after_a_warmup(device: str, tmp_path: Path) -> None:
  if device != "cpu" and not wp.is_cuda_available():
    pytest.skip("needs a GPU")
  subprocess.run([sys.executable, "-m", "raywarp.cli", "warmup", "--device", device], check=True)
  (example,) = re.findall(r"^```python\n(.*?)^```", (REPO / "README.md").read_text(), re.MULTILINE | re.DOTALL)
  script = tmp_path / "example.py"
  script.write_text(f"import warp\nwarp.set_device({device!r})\n{example}{_REPORT}")
  # From another folder: raywarp is imported as installed.
  shown = subprocess.run([sys.executable, str(script)], check=True, cwd=tmp_path, capture_output=True, text=True).stdout
  compiled = set(re.findall(r"^Module (\S+) .*\(compiled\)$", shown, re.MULTILINE))
  assert not compiled & {module.name for module in programs.warp_modules(software_pixels=True)}
  assert "OptiX modules compiled: 0" in shown


# Rough materials without anti-aliasing (the fast program), then every edit that moves a scene to
# another program or version, one after the other.
_EDITS = """
import numpy as np
import raywarp as rw
b = rw.SceneBuilder()
rough = b.add_material(rw.Material(base_color=(0.7, 0.6, 0.5), specular_roughness=0.8))
b.add_instance("box", material=rough, size=(4.0, 4.0, 0.1))
b.add_instance("sphere", material=rough, size=(0.3, 0.3, 0.3), xform=np.c_[np.eye(3), (0.0, 0.0, 0.5)])
b.add_light(rw.Light.point((1.0, -1.0, 3.0), intensity=80.0))
scene = rw.upload(b.build(), "cuda:0")
EDITS = (
  {"reflections.max_roughness": 1.0},
  {"transparency.enabled": False},
  {"transparency.max_layers": 1},
  {"reflections.enabled": False},
  {"shadows.enabled": False},
  {"shadows.max_casters": 2},
  {"shadows.translucent": "off"},
  {"shadows.samples": 1},
  {"shadows.filter": "off"},
  {"lighting.max_exact": 4},
  {"lighting.area_lights": "point"},
  {"lighting.light_grid": False},
  {"lighting.emissive_lights": False},
  {"lighting.contact_ao": 0.0},
  {"gi.enabled": False},
  {"openpbr.layers": False},
  {"surfaces.anisotropy": 1},
  {"aa.mode": "none"},
  {"aa.mode": "taa", "aa.scale": 2 / 3},
  {"post.bloom_strength": 0.0},
)
for start in ({"aa.mode": "none"}, {}):
  for edit in EDITS:
    settings = rw.RenderSettings().replace(start)
    with rw.Renderer(scene, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(64, 64), settings=settings) as r:
      r.camera_pose.assign(np.array([[[0.0, 0.0, 5.0, 0.0, 0.0, 0.0, 1.0]]], np.float32))
      r.render(seed=0)
      r.update_settings(edit)
      r.render(seed=1)
"""


@pytest.mark.slow  # compiles every program of raywarp on a machine that has none yet
@pytest.mark.skipif(not wp.is_cuda_available(), reason="needs a GPU")
def test_no_edit_of_the_settings_compiles_after_a_warmup(tmp_path: Path) -> None:
  subprocess.run([sys.executable, "-m", "raywarp.cli", "warmup", "--device", "cuda:0"], check=True)
  script = tmp_path / "edits.py"
  script.write_text(_EDITS + _REPORT)
  shown = subprocess.run([sys.executable, str(script)], check=True, cwd=tmp_path, capture_output=True, text=True).stdout
  assert not re.findall(r"^Module (\S+) .*\(compiled\)$", shown, re.MULTILINE)
  assert "OptiX modules compiled: 0" in shown
