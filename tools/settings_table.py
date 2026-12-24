"""Generated tables of the docs: the source of truth is the code (the settings' field metadata,
`RenderSettings.fields_table()`; the OpenPBR inputs' coverage,
`scene.model.openpbr.COVERAGE`; the MuJoCo material mapping of
`raywarp.integrations.mujoco.materials`; the benchmark's `scene.toml` files).

  python tools/settings_table.py          # check: exit 1 when a generated region is stale
  python tools/settings_table.py --write  # rewrite the regions in place

Regions (between `<!-- <name>:begin ... -->` and `<!-- <name>:end -->` lines):
  settings-table    docs/settings.md: every field, its meaning, values, default, and a change
  openpbr-inputs    docs/scenes.md: every OpenPBR input, its record, default and coverage
  mujoco-materials  docs/scenes.md: MuJoCo material fields -> OpenPBR (`openpbr_materials`'s table)
  benchmark-scenes  benchmarks/README.md: every scene.toml, its source and licence
"""

from __future__ import annotations

import argparse
import dataclasses
import inspect
import re
import sys
import tomllib
import types
import typing
from pathlib import Path
from typing import Final

from raywarp.settings import RenderSettings

ROOT = Path(__file__).resolve().parent.parent
FILES = {
  ROOT / "docs" / "settings.md": ("settings-table",),
  ROOT / "docs" / "scenes.md": ("openpbr-inputs", "mujoco-materials"),
  ROOT / "benchmarks" / "README.md": ("benchmark-scenes",),
}
# Column where the meaning starts in the mapping table of `raywarp.integrations.mujoco.materials`'
# docstring.
_MEANING: Final = 27
_REBUILDS: Final = {
  "gi": "bakes the indirect light again",
  "light_grid": "builds the light grid again",
  "all": "bakes the indirect light and builds the light grid again",
}


# Meanings for the fields whose docstring does not open with a short sentence of its own.
_MEANINGS: Final = {
  "outputs.roughness": "roughness of the first hit, with textures",
  "outputs.metallic": "metallic value of the first hit, with textures",
  "outputs.direct": "the first hit's radiance from the lights",
  "outputs.indirect": "the first hit's radiance from everything else but its own glow",
  "aa.spp": "samples per pixel along each axis: 2 traces 4 rays per pixel",
  "aa.mode": "`'taa'` blends each frame with the ones before; `'none'` renders each frame on its own",
  "shadows.max_casters": "lights that get shadow rays at a point, the strongest first",
  "shadows.translucent": "whether glass blocks shadow rays, tints the light, or lets it pass",
  "shadows.filter": "`'penumbra'` smooths soft shadows in the image",
  "lighting.area_lights": "lights with their real size (`'ltc'`), or as points",
  "lighting.light_grid": "shade only the lights that a stored grid says are visible; `'auto'`: from 17 lights on",
  "lighting.emissive_lights": "glowing panels, tubes and balls also light the scene",
  "lighting.max_exact": "lights shaded in full at a point, the strongest first",
  "lighting.multi_bounce_ao": "brighten dark corners by the light that bounces more than once in them",
  "lighting.directional_specular_ao": "darken reflections of the sky by the direction it is blocked from",
  "reflections.enabled": "one reflected ray on smooth surfaces",
  "reflections.shadows": "which lights cast shadows inside reflections: directional ones or none",
  "reflections.max_exact": "lights shaded in full at a reflected point; the rest add no highlight",
  "transparency.enabled": "see-through surfaces; `'auto'`: when the scene has some",
  "transparency.max_layers": "surfaces a camera ray lights; the ones between them only tint it",
  "gi.enabled": "indirect light from a grid of probes",
  "gi.spacing": "distance between probes [m]; `None`: chosen from the scene",
  "gi.max_probes": "probes at most; the spacing grows to fit",
  "gi.bounds": "the box that the probes cover, two corners; `None`: the fixed scenery",
  "gi.update_every": "0: baked once; N: one more update every N renders",
  "gi.relight": "when a world whose lights or materials changed is baked again",
  "openpbr.diffuse_roughness": "rough matte surfaces, such as plaster, look flatter; `'auto'`: when a material asks for it",
  "openpbr.layers": "anisotropy, fuzz, coat and detail normals; `'auto'`: the ones that a material uses",
  "surfaces.anisotropy": "texture samples at grazing angles, at most",
  "surfaces.shading": "`'pbr'`, or `'unlit'`: the base colour as it is",
  "surfaces.foliage_mip_coverage": "how much far cut-out leaves are kept from thinning; 0: off",
  "post.tone_mapper": "the curve from light to display colours",
  "exposure.mode": "measured from the image, or set by `ev100`",
  "exposure.metering": "which pixels count: all, the middle more, or a disc in the middle",
  "exposure.min_ev": "lowest exposure value that metering may give",
  "exposure.max_ev": "highest exposure value that metering may give",
  "exposure.adaptation": "measured once and kept, followed smoothly, or measured anew on every frame",
  "grading.kelvin": "white balance, the colour temperature [K]",
  "grading.tint": "white balance, between green and magenta",
  "grading.lift": "added to the dark tones, per channel",
  "grading.gamma": "curve of the middle tones, per channel, above 0",
  "grading.gain": "scale of the bright tones, per channel",
  "grading.lut": "a colour table by name, or the path of a `.cube` file",
  "grading.saturation": "strength of the colours; 0: grey",
  "sensor.vignette": "darkening towards the corners: a1, a2, a3 of 1 + a1 r^2 + a2 r^4 + a3 r^6",
  "sensor.response": "the response curve: toe, shoulder, centre, gamma",
  "sensor.jpeg_quality": "quality of the JPEG artefacts to add; 0: none",
  "sensor.range_noise": "noise of the range camera: sigma0 [m], z0 [m], k [1/m]",
  "sensor.depth": "the kind of depth camera to imitate",
  "sensor.min_depth": "nearest valid depth [m]",
  "sensor.max_depth": "farthest valid depth [m]",
  "sensor.ray_rolling_shutter": "trace each row from its own camera pose instead of warping the image",
  "performance.traversal": "raywarp's software tracer, or OptiX; `'auto'`: OptiX on GPUs with RT cores",
}


def _value(value: object) -> str:
  """A default as code: frozensets as sorted sets, everything else as its repr."""
  if isinstance(value, frozenset):
    return "{" + ", ".join(repr(v) for v in sorted(value)) + "}"
  return repr(value)


def _attributes(cls: type) -> dict[str, str]:
  """Field name -> its text under `Attributes:` in the docstring of settings group `cls`."""
  out: dict[str, str] = {}
  names: list[str] = []
  for line in (inspect.getdoc(cls) or "").partition("Attributes:\n")[2].splitlines():
    if entry := re.match(r"  ([a-z_0-9, ]+): (.*)", line):
      names = entry[1].split(", ")
      out |= dict.fromkeys(names, entry[2])
    elif line.startswith("    "):
      out |= {name: f"{out[name]} {line.strip()}" for name in names}
    elif line:
      break
  return out


def _opening(text: str) -> str:
  """The first clause of `text`, without its remarks in parentheses and the range at its end."""
  while (short := re.sub(r" ?\([^()]*\)", "", text)) != text:
    text = short
  clause = re.split(r"[;:]|\.(?:\s|$)", text, maxsplit=1)[0]
  return re.sub(r",? (?:in `?\[.*\]`?|1 to \d+|in \d+\.\.\d+)$", "", clause).strip()


def _allowed(f: dataclasses.Field[object], hint: object) -> str:
  """The values that field `f` annotated `hint` takes, in words."""
  while isinstance(hint, typing.TypeAliasType):
    hint = hint.__value__
  if typing.get_origin(hint) in {typing.Union, types.UnionType}:
    return " or ".join(_allowed(f, member) for member in typing.get_args(hint))
  if hint is types.NoneType:
    none = f.metadata.get("none")
    return f"`None` ({none})" if none else "`None`"
  if typing.get_origin(hint) is typing.Literal:
    return ", ".join(f"`{choice!r}`" for choice in typing.get_args(hint))
  if typing.get_origin(hint) is tuple:
    return f"{len(typing.get_args(hint))} numbers" if float in typing.get_args(hint) else "2 corners"
  if hint is bool:
    return "`True`, `False`"
  if hint is str:
    return "text"
  limits = f.metadata.get("limits")
  if hint in {int, float} and limits is not None:
    return limits.describe()
  if isinstance(hint, type) and dataclasses.is_dataclass(hint):
    return f"`{hint.__name__}`"
  raise ValueError(f"no words for the values of {f.name}: {hint}")


def settings_table() -> str:
  """The markdown table of every field; "in place": a change that a captured graph follows.

  Raises:
    ValueError: for a field without a description, or a `_MEANINGS` entry without a field.
  """
  rows = ["| setting | meaning | values | default | a change |", "| --- | --- | --- | --- | --- |"]
  groups = {g.name: type(RenderSettings().group(g.name)) for g in dataclasses.fields(RenderSettings)}
  docs = {group: _attributes(cls) for group, cls in groups.items()}
  hints = {group: typing.get_type_hints(cls) for group, cls in groups.items()}
  fields = {f"{group}.{f.name}": f for group, cls in groups.items() for f in dataclasses.fields(cls)}
  if unknown := _MEANINGS.keys() - fields.keys():
    raise ValueError(f"_MEANINGS describes fields that are gone: {sorted(unknown)}")
  for f in RenderSettings.fields_table():
    group, _, name = f.name.partition(".")
    meaning = _MEANINGS.get(f.name) or _opening(docs[group].get(name, ""))
    if not meaning:
      raise ValueError(f"{f.name} has no description under `Attributes:` in its group's docstring")
    values = _allowed(fields[f.name], hints[group][name])
    change = "in place" if f.in_memory else "" if f.rebuild is None else _REBUILDS[f.rebuild]
    rows.append(f"| `{f.name}` | {meaning} | {values} | `{_value(f.default)}` | {change} |")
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


def benchmark_scenes() -> str:
  """The markdown table of the benchmark's scenes, as their `scene.toml` files describe them."""
  rows = ["| scene | what it is | licence | source |", "| --- | --- | --- | --- |"]
  for path in sorted((ROOT / "benchmarks" / "scenes").glob("*/scene.toml")):
    scene = tomllib.loads(path.read_text())
    source = scene["source"]
    if source.startswith("https://"):
      source = f"[{source.split('/')[2].removeprefix('www.')}]({source})"
    rows.append(f"| `{path.parent.name}` | {scene['title']} | {scene['licence']} | {source} |")
  return "\n".join(rows)


GENERATORS = {
  "settings-table": settings_table,
  "openpbr-inputs": openpbr_inputs,
  "mujoco-materials": mujoco_materials,
  "benchmark-scenes": benchmark_scenes,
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
