"""UsdShade.Material -> core material: the surface shader the render contexts pick (USD's rule,
`Options.material_contexts`), converted by `preview.py` (UsdPreviewSurface) or the context's
`MaterialBaker` (MaterialX and MDL), cached per material in the `ShadeContext` (`context.py`).
A shader's id is UsdShade's: `info:id` only when `info:implementationSource` is "id"
(`GetShaderId`); a "sourceAsset" shader is its asset (Isaac Sim's collected assets author an MDL
asset and a stale `info:id = "UsdPreviewSurface"` on the same shader).
"""

from __future__ import annotations

import dataclasses
import importlib.metadata
from types import ModuleType
from typing import Final

from pxr import UsdShade

from raywarp.formats.usd import util
from raywarp.formats.usd.materials import mtlx_direct
from raywarp.formats.usd.materials.context import (
  DISPLAY_EMISSION_ATTR,
  FALLBACK,
  MTLX_UNLIT,
  UNLIT_ATTR,
  VERTEX_COLOR_ATTR,
  MeshNeeds,
  ShadeContext,
  with_flags,
)
from raywarp.formats.usd.materials.preview import preview_surface
from raywarp.scene.model.material import Material
from raywarp.scene.model.types import MaterialFlags, MaterialId

# Sentinel name returned by `mdl.baker.ERROR` when MDL/MaterialX compilation fails.
_MDL_ERROR_NAME: Final = "<mdl error>"


def _is_mdl(shader: UsdShade.Shader) -> bool:
  """Whether a shader is an MDL material the MDL baker converts: its implementation is a `.mdl`
  source asset (`info:mdl:sourceAsset`, or a universal `info:sourceAsset`, which USD returns for
  every source type: an OSL or GLSL file there is not MDL)."""
  if shader.GetImplementationSource() != "sourceAsset":
    return False
  asset = shader.GetSourceAsset("mdl")
  return asset is not None and asset.path.lower().endswith(".mdl")


def is_materialx(shader: UsdShade.Shader) -> bool:
  """Whether `shader` is a MaterialX surface shader: one `mtlx_direct` reads, or another of the
  MaterialX library.

  Raises:
    ImportError: for the latter without the `MaterialX` package.
  """
  node = str(shader.GetShaderId() or "")
  return node.startswith("ND_") and (mtlx_direct.is_surface(shader) or library(node).is_surface(shader))


def library(node: str) -> ModuleType:
  """The module of the MaterialX library, for a network of surface `node` (`materialx.py`).

  Raises:
    ImportError: without the `MaterialX` package.
  """
  try:
    from raywarp.formats.usd.materials import materialx  # noqa: PLC0415  # only for the networks that need it
  except ModuleNotFoundError as exc:
    if exc.name is None or exc.name.split(".")[0] != "MaterialX":
      raise
    raise _missing(node) from exc
  return materialx


def library_version(node: str) -> str:
  """The version of the MaterialX library, which is not loaded (`library`).

  Raises:
    ImportError: without the `MaterialX` package.
  """
  try:
    return importlib.metadata.version("materialx")
  except importlib.metadata.PackageNotFoundError as exc:
    raise _missing(node) from exc


def _missing(node: str) -> ImportError:
  """The error of a network of surface `node` without the `MaterialX` package."""
  return ImportError(f"MaterialX shader {node} requires 'materialx' (install raywarp[usd])")


def _maps(shader: UsdShade.Shader, context: str, contexts: tuple[str, ...]) -> bool:
  """Whether the converters map `shader`, connected to the surface output of render context
  `context` ("": universal): "mtlx" a MaterialX surface shader, "mdl" an MDL material; universal
  a UsdPreviewSurface, a MaterialX surface shader, or an MDL material when `contexts` names
  "mdl"."""
  if context == "mtlx":
    return is_materialx(shader)
  if context == "mdl":
    return _is_mdl(shader)
  preview = shader.GetShaderId() == "UsdPreviewSurface"
  return preview or is_materialx(shader) or ("mdl" in contexts and _is_mdl(shader))


def material(ctx: ShadeContext, material: UsdShade.Material) -> tuple[MaterialId, MeshNeeds]:
  """(material id, mesh attributes it reads) of a bound UsdShade.Material, cached by path."""
  key = str(material.GetPath())
  if key not in ctx.materials:
    ctx.report.count("formats.usd.materials.select")
    mat, needs = _convert(ctx, material)
    if mat.displacement is not None:
      terminal = material.GetDisplacementOutput()
      if not terminal or not terminal.HasConnectedSource():
        ctx.report.approx("UsdPreviewSurface.displacement.no_terminal", material.GetPrim())
    attr = material.GetPrim().GetAttribute(VERTEX_COLOR_ATTR)
    primvar = attr.Get() if attr and attr.HasAuthoredValue() else None
    if primvar:
      mat = with_flags(mat, MaterialFlags.VERTEX_COLOR)
      needs = dataclasses.replace(needs, color=str(primvar))
    for name, flag in ((UNLIT_ATTR, MaterialFlags.UNLIT), (DISPLAY_EMISSION_ATTR, MaterialFlags.DISPLAY_EMISSION)):
      attr = material.GetPrim().GetAttribute(name)
      if attr and attr.HasAuthoredValue() and bool(attr.Get()):
        mat = with_flags(mat, flag)
    ctx.materials[key] = (ctx.builder.add_material(mat), needs)
  return ctx.materials[key]


def _surface(material: UsdShade.Material, context: str) -> UsdShade.Shader | None:
  """The shader whose output feeds the material's surface output of render context `context`,
  through any NodeGraph outputs between them (USD's value-producing attribute)."""
  output = material.GetSurfaceOutput(context)
  if not (output and output.HasConnectedSource()):
    return None
  producers = UsdShade.Utils.GetValueProducingAttributes(output)
  prim = producers[0].GetPrim() if producers else None
  return UsdShade.Shader(prim) if prim is not None and prim.IsA(UsdShade.Shader) else None


def _pick(ctx: ShadeContext, material: UsdShade.Material) -> UsdShade.Shader | None:
  """The surface shader converted, by USD's render-context rule: the first of `contexts`
  whose surface output connects a shader it maps (`_maps`), else the universal output's.
  Without one: the first connected surface shader (converted as unknown: reported), else the
  first shader child that is a surface the universal context maps (never a texture or
  primvar reader), else None."""
  connected = [(c, _surface(material, c)) for c in (*ctx.contexts, "")]
  for context, shader in connected:
    if shader is not None and _maps(shader, context, ctx.contexts):
      return shader
  unknown = next((shader for _, shader in connected if shader is not None), None)
  if unknown is not None:
    return unknown
  children = (UsdShade.Shader(c) for c in material.GetPrim().GetChildren() if c.IsA(UsdShade.Shader))
  return next((c for c in children if _maps(c, "", ctx.contexts)), None)


def _convert_shader(ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[Material, MeshNeeds]:
  """Converts a single surface shader."""
  if shader.GetShaderId() == "UsdPreviewSurface":
    return preview_surface(ctx, shader)
  if is_materialx(shader):
    return mtlx_direct.convert(ctx, shader) or _convert_library(ctx, shader)
  if "mdl" in ctx.contexts and _is_mdl(shader):
    return ctx.baker.convert(ctx, shader)
  kind = shader.GetShaderId() or "/".join(shader.GetSourceTypes()) or "?"
  ctx.report.drop(f"material.unknown_shader:{kind}", shader.GetPrim())
  return FALLBACK, MeshNeeds()


def _convert_library(ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[Material, MeshNeeds]:
  """Converts a MaterialX surface through the MaterialX library and the MDL baker."""
  node = str(shader.GetShaderId() or "")
  mat, needs = ctx.baker.convert(ctx, shader)
  if mat.name != _MDL_ERROR_NAME:
    mat = mtlx_direct.extensions(util.shader_inputs(shader.GetPrim()), mat)
    if node.startswith(MTLX_UNLIT):
      # Unlit: the distilled emission is its color, nothing else shows (no base to light).
      mat = with_flags(dataclasses.replace(mat, base_color=(0.0, 0.0, 0.0)), MaterialFlags.UNLIT)
  return mat, needs


def baked_surface(ctx: ShadeContext, material: UsdShade.Material) -> UsdShade.Shader | None:
  """The shader `_convert` hands the MDL baker for `material`: an MDL shader, or a MaterialX one
  `mtlx_direct` does not cover (None: another surface wins)."""
  shader = _pick(ctx, material)
  if shader is None or shader.GetShaderId() == "UsdPreviewSurface":
    return None
  if is_materialx(shader):
    return shader if mtlx_direct.read(ctx, shader) is None else None
  return shader if "mdl" in ctx.contexts and _is_mdl(shader) else None


def _convert(ctx: ShadeContext, material: UsdShade.Material) -> tuple[Material, MeshNeeds]:
  """Material of a UsdShade.Material: UsdPreviewSurface, else a MaterialX surface or an MDL
  shader (`ShadeContext.baker`). Failed MDL/MaterialX compiles visibly return `baker.ERROR`."""
  name = str(material.GetPath())
  shader = _pick(ctx, material)
  if shader is None:
    ctx.report.drop("material.no_surface", material.GetPrim())
    return dataclasses.replace(FALLBACK, name=name), MeshNeeds()
  mat, needs = _convert_shader(ctx, shader)
  return dataclasses.replace(mat, name=name), needs
