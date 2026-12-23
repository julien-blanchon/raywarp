"""What the shaders of a stage ask of the MDL converter, read without the MDL SDK or MaterialX.

`bound_shaders` finds the shaders a read hands the MDL baker. `Shading.of` reads one: an MDL
shader's module, material and authored inputs, or a MaterialX surface's authored network. Its key
names the conversion's result (`memo`).
"""

from __future__ import annotations

import dataclasses
import os
from pathlib import Path
from typing import TYPE_CHECKING, Final, final

from pxr import Sdf, Usd, UsdShade

from raywarp.formats.usd import util
from raywarp.formats.usd.materials import udim
from raywarp.formats.usd.materials.mdl.modules import Input
from raywarp.formats.usd.materials.select import baked_surface, is_materialx, library_version

if TYPE_CHECKING:
  from raywarp.formats.usd.materials.context import ShadeContext

# The packages that decide a conversion and its bakes: their digest is part of the disk-cache keys.
CODE: Final = ("raywarp.formats.usd.materials", "raywarp.scene.images", "raywarp.scene.model")
# The distiller target: the SDK's PBR model closest to the OpenPBR subset the core renders.
TARGET: Final = "transmissive_pbr"
_SOURCE_ASSET: Final = "info:mdl:sourceAsset"


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Shading:
  """An MDL material's source (authored and resolved module, material name), its arguments, its
  search roots (the directories of the layers authoring it) and its results key. A MaterialX
  surface has its key only: the converter generates its module."""

  key: tuple[str, ...]
  authored: str = ""
  resolved: str = ""
  name: str = ""
  inputs: tuple[Input, ...] = ()
  roots: tuple[str, ...] = ()

  @staticmethod
  def of(ctx: ShadeContext, shader: UsdShade.Shader) -> Shading:
    """The shading of `shader` (its inputs read: connections reported)."""
    if is_materialx(shader):
      return Shading(key=("mtlx", library_version(str(shader.GetShaderId())), *_network(ctx, shader)))
    prim = shader.GetPrim()
    asset = util.get(prim.GetAttribute(_SOURCE_ASSET)) if prim.HasAttribute(_SOURCE_ASSET) else shader.GetSourceAsset("mdl")
    authored = asset.path if isinstance(asset, Sdf.AssetPath) else ""
    resolved = util.asset_path(asset)
    name = shader.GetSourceAssetSubIdentifier("mdl") or Path(authored).stem
    inputs = _inputs(ctx, shader)
    key = (resolved or authored, name, *sorted(f"{i.name}={i.value!r}@{i.space}{i.tiles or ''}" for i in inputs))
    return Shading(key=key, authored=authored, resolved=resolved, name=name, inputs=inputs, roots=_layer_dirs(prim))


def bound_shaders(ctx: ShadeContext, stage: Usd.Stage) -> list[UsdShade.Shader]:
  """The surface shaders the read hands the MDL baker: of each material the stage reader's
  scan found bound (`ShadeContext.bound`), the one `select.baked_surface` picks."""
  out: dict[Sdf.Path, UsdShade.Shader] = {}
  for target in ctx.bound:
    material = UsdShade.Material(stage.GetPrimAtPath(target))
    shader = baked_surface(ctx, material) if material else None
    if shader is not None:
      out.setdefault(shader.GetPrim().GetPath(), shader)
  return list(out.values())


def _layer_dirs(prim: Usd.Prim) -> tuple[str, ...]:
  """Directories of the layers authoring the shader's source asset (its search roots)."""
  attr = prim.GetAttribute(_SOURCE_ASSET)
  stack = attr.GetPropertyStack(Usd.TimeCode.Default()) if attr else []
  return tuple(os.path.dirname(s.layer.realPath) for s in stack if s.layer.realPath)  # noqa: PTH120  # string paths


def _inputs(ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[Input, ...]:
  """The shader's authored input values (connections to other shaders and files that do not resolve:
  reported, skipped; an empty asset path: skipped)."""
  out: list[Input] = []
  for inp in shader.GetInputs():
    v, attr = util.producing(inp)
    if attr is not None and attr.GetName().startswith("outputs:"):
      ctx.report.drop(f"mdl.input_connection:{inp.GetBaseName()}", shader.GetPrim())
      continue
    if v is None or attr is None:
      continue
    tiles = None
    if isinstance(v, Sdf.AssetPath) and udim.is_template(v.path):
      tiles = udim.find(ctx.udims, v.path, attr)
      v = Sdf.AssetPath(v.path, "" if tiles is None else tiles.template)
    if isinstance(v, Sdf.AssetPath) and not v.resolvedPath:
      # `@@` is "no texture" (the parameter's default, e.g. OmniPBR's unused slots): not reported.
      util.report_unresolved(v, inp.GetAttr(), ctx.report)
      continue
    space = util.colorspace_of(attr, report=ctx.report, where=shader.GetPrim()) if isinstance(v, Sdf.AssetPath) else None
    out.append(Input(name=inp.GetBaseName(), value=v, space=space, tiles=tiles))
  return tuple(out)


def _network(ctx: ShadeContext, surface: UsdShade.Shader) -> list[str]:
  """A MaterialX network as text, whatever its prims are named: per shader (numbered as found) its
  node and each input's connection, or value, type and color space, a UDIM set by its tiles."""
  numbers = {surface.GetPath(): 0}
  shaders = [surface]
  out: list[str] = []
  for shader in shaders:  # grows as connections are found
    out.append(str(shader.GetShaderId()))
    for inp in shader.GetInputs():
      value, attr = util.producing(inp)
      if attr is not None and attr.GetName().startswith("outputs:"):
        source = attr.GetPrim()
        if source.GetPath() not in numbers:
          numbers[source.GetPath()] = len(shaders)
          shaders.append(UsdShade.Shader(source))
        out.append(f"{inp.GetBaseName()}<-{numbers[source.GetPath()]}.{attr.GetBaseName()}")
        continue
      tiles = None
      if attr is not None and isinstance(value, Sdf.AssetPath) and udim.is_template(value.path):
        tiles = udim.find(ctx.udims, value.path, attr)
      out.append(f"{inp.GetFullName()}:{inp.GetTypeName()}={value!r}@{util.colorspace_name(attr)}{tiles or ''}")
  return out
