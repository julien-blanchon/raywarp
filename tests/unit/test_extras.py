"""Without its extra, each entry point says what to install."""

from __future__ import annotations

import subprocess
import sys

import pytest

from raywarp._base.extras import MissingExtraError, require_extra

# (package that is missing, code that needs it, its extra)
CASES = {
  "usd scene": ("pxr", "import raywarp.formats.usd as usd; usd.load('a.usd', cache=None)", "usd"),
  "usd settings": ("pxr", "import raywarp.formats.usd as usd; usd.settings('a.usd')", "usd"),
  "newton": ("newton", "import raywarp.integrations.newton", "newton"),
  "mujoco": ("mujoco", "import raywarp.integrations.mujoco as m; m.scene", "mujoco"),
  "mujoco_warp": ("mujoco_warp", "import raywarp.integrations.mujoco as m; m.scene", "mujoco"),
  "prepare": ("pxr", "from raywarp import cli; cli.main(['prepare', 'a.usd', '-o', 'out/a.rayw'])", "usd"),
  "convert": ("mujoco", "from raywarp import cli; cli.main(['convert', 'a.glb', 'a.xml'])", "mujoco"),
  "mjcf": (
    "mujoco",
    "from pathlib import Path; from raywarp.viewer import scenes; scenes.load(scenes.Entry('a', 'a', 'mjcf', Path('a.xml')), 'cpu')",
    "mujoco",
  ),
}


@pytest.mark.parametrize("case", CASES)
def test_a_missing_extra_is_named_with_its_install_command(case: str, tmp_path) -> None:
  package, code, extra = CASES[case]
  run = subprocess.run(
    [sys.executable, "-c", f"import sys; sys.modules[{package!r}] = None; {code}"],
    cwd=tmp_path,
    capture_output=True,
    text=True,
    timeout=300,
    check=False,
  )
  assert run.returncode == 1
  assert run.stderr.splitlines()[-1].endswith(f'{package} is not installed: pip install "raywarp[{extra}]"'), run.stderr
  if "cli.main" in code:
    assert "Traceback" not in run.stderr


def test_a_package_that_the_extra_lacks_itself_raises_as_it_is(tmp_path, monkeypatch) -> None:
  (tmp_path / "half_installed.py").write_text("import not_there_at_all")
  monkeypatch.syspath_prepend(tmp_path)
  with pytest.raises(ModuleNotFoundError, match="not_there_at_all") as raised:
    require_extra("half_installed", extra="usd")
  assert not isinstance(raised.value, MissingExtraError)
