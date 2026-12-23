"""Generated tables of the docs: the source of truth is the code (the settings' field metadata,
`RenderSettings.fields_table()`; the OpenPBR inputs' coverage,
`scene.model.openpbr.COVERAGE`; the MuJoCo material mapping of
`raywarp.integrations.mujoco.materials`).

  python tools/settings_table.py          # check: exit 1 when a generated region is stale
  python tools/settings_table.py --write  # rewrite the regions in place

Regions (between `<!-- <name>:begin ... -->` and `<!-- <name>:end -->` lines):
  settings-table    docs/settings.md: every field, its default, and what a change of it does
  openpbr-inputs    docs/scenes.md: every OpenPBR input, its record, default and coverage
  mujoco-materials  docs/scenes.md: MuJoCo material fields -> OpenPBR (`openpbr_materials`'s table)
"""

from __future__ import annotations

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Final

from raywarp.settings import RenderSettings

ROOT = Path(__file__).resolve().parent.parent
FILES = {
  ROOT / "docs" / "settings.md": ("settings-table",),
  ROOT / "docs" / "scenes.md": ("openpbr-inputs", "mujoco-materials"),
}
# Column where the meaning starts in the mapping table of `raywarp.integrations.mujoco.materials`'
# docstring.
_MEANING: Final = 27
_REBUILDS: Final = {"gi": "bakes the indirect light again", "light_grid": "builds the light grid again"}


def _value(value: object) -> str:
  """A default as code: frozensets as sorted sets, everything else as its repr."""
  if isinstance(value, frozenset):
    return "{" + ", ".join(repr(v) for v in sorted(value)) + "}"
  return repr(value)


def settings_table() -> str:
  """The markdown table of every field; "in place": a change that a captured graph follows."""
  rows = ["| setting | default | a change |", "| --- | --- | --- |"]
  for f in RenderSettings.fields_table():
    change = "in place" if f.in_memory else "" if f.rebuild is None else _REBUILDS[f.rebuild]
    rows.append(f"| `{f.name}` | `{_value(f.default)}` | {change} |")
  return "\n".join(rows)


def openpbr_inputs() -> str:
  """The markdown table of every OpenPBR input: where it lives (`Material` field, `extras`, or a
  texture only), its default and how the core renders it (`openpbr.COVERAGE`)."""
  from raywarp.scene.model.material import GEOMETRY_INPUTS, Material, OpenPbrExtras
  from raywarp.scene.model.openpbr import COVERAGE

  core, extras = vars(Material()), {f.name: f.default for f in dataclasses.fields(OpenPbrExtras)}
  rows = ["| input | in | default | status | rendered as |", "| --- | --- | --- | --- | --- |"]
  for name, c in COVERAGE.items():
    where, default = ("`Material`", f"`{core[name]!r}`") if name in core else ("`extras`", f"`{extras.get(name)!r}`")
    if name in GEOMETRY_INPUTS:
      where, default = ("`Slot.GEOMETRY_NORMAL`", "") if name == "geometry_normal" else ("`extras.textures`", "")
    rows.append(f"| `{name}` | {where} | {default} | {c.status} | {c.how} |")
  return "\n".join(rows)


def mujoco_materials() -> str:
  """The markdown table of the mapping table in `raywarp.integrations.mujoco.materials`' docstring:
  a row is indented 2 spaces, its meaning starts at column `_MEANING` (on the next line after a
  longer field), continuation lines are indented more."""
  from raywarp.integrations.mujoco import materials

  doc = materials.__doc__ or ""
  start = doc.index("\n\n", doc.index("`openpbr_materials` gives")) + 2
  rows: list[list[str]] = []
  for line in doc[start : doc.index("\n\n", start)].splitlines():
    if line.startswith("   "):
      rows[-1][1] = f"{rows[-1][1]} {line.strip()}".strip()
    elif line[_MEANING - 1 : _MEANING] == " ":
      rows.append([line[:_MEANING].strip(), line[_MEANING:].strip()])
    else:
      rows.append([line.strip(), ""])
  out = ["| MuJoCo | OpenPBR `rw.Material` |", "| --- | --- |"]
  return "\n".join(out + [f"| `{key}` | {value.replace('|', '/')} |" for key, value in rows])


GENERATORS = {
  "settings-table": settings_table,
  "openpbr-inputs": openpbr_inputs,
  "mujoco-materials": mujoco_materials,
}


def regenerate(text: str, name: str) -> str:
  """`text` with region `name` replaced by its generated content.

  Raises:
    ValueError: when the region's markers are missing.
  """
  begin, end = f"<!-- {name}:begin", f"<!-- {name}:end -->"
  start = text.find(begin)
  stop = text.find(end)
  if start < 0 or stop < start:
    raise ValueError(f"region {name!r} not found")
  head = text.index("\n", start) + 1  # keep the begin marker line
  return text[:head] + GENERATORS[name]() + "\n" + text[stop:]


def stale() -> list[str]:
  """The (file, region) pairs whose content differs from the generated one."""
  out = []
  for path, names in FILES.items():
    text = path.read_text()
    out += [f"{path.relative_to(ROOT)}: {name}" for name in names if regenerate(text, name) != text]
  return out


def main() -> None:
  """Checks (default) or rewrites (--write) the generated regions."""
  parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
  parser.add_argument("--write", action="store_true", help="rewrite the regions in place")
  args = parser.parse_args()
  if args.write:
    for path, names in FILES.items():
      text = path.read_text()
      for name in names:
        text = regenerate(text, name)
      path.write_text(text)
    return
  bad = stale()
  if bad:
    print("stale generated regions (run python tools/settings_table.py --write):\n  " + "\n  ".join(bad))
    sys.exit(1)


if __name__ == "__main__":
  main()
