"""`SdkBaker`: the `context.MaterialBaker` of MDL shaders and MaterialX surfaces.

A material's conversion is a file of the disk cache (`memo`), named by what the stage says of it
(`shading`). The read replays the conversions it finds and has the `converter` make the others: all
the bound materials' at the first one it meets. A read that finds every conversion imports neither
the converter nor the MDL SDK nor MaterialX. Without a usable MDL SDK a missing conversion raises
`sdk.MdlSdkError` (no grey materials: such a scene once rendered dark with nothing failing).
"""

from __future__ import annotations

import dataclasses
import os
from typing import TYPE_CHECKING, final

from raywarp.formats.usd.materials.mdl import memo, modules
from raywarp.formats.usd.materials.mdl.shading import Shading, bound_shaders
from raywarp.scene.images import files
from raywarp.scene.model.report import LoadReport

if TYPE_CHECKING:
  from pathlib import Path

  from pxr import Sdf, Usd, UsdShade

  from raywarp.formats.usd.materials.context import MeshNeeds, ShadeContext
  from raywarp.scene.model.material import Material


@final
class SdkBaker:
  """The MDL and MaterialX materials of one stage read (see the module docstring)."""

  def __init__(self, cache_dir: Path | None = None) -> None:
    """`cache_dir`: the disk cache of conversions and bakes (`<cache_dir>/mdl/`; None: off)."""
    self.directory = cache_dir
    self.stats = memo.Stats()
    self.modules = modules.Modules()
    self.images = memo.Images(cache_dir)
    self.prepared = False
    self.shadings: dict[Sdf.Path, tuple[Shading, LoadReport]] = {}  # with its report, until converted
    self.conversions: dict[tuple[str, ...], memo.Conversion] = {}  # by results key
    self.made: set[tuple[str, ...]] = set()  # the ones the converter made: not from the disk cache
    self.results: dict[tuple[str, ...], tuple[Material, MeshNeeds]] = {}

  def dependencies(self) -> list[str]:
    """The .mdl modules read and the texture files their materials read (a packaged one: its
    package on disk), except the files of raywarp's MDL library and of the bundled SDK: code, which
    the `.rayw` key versions (`api.cache_key`), at other paths on every machine."""
    found = {files.container(str(dep[0])) for conversion in self.conversions.values() for dep in conversion.deps}
    code = (str(modules.LIBRARY), modules.SDK_ROOT)
    roots = tuple({os.path.join(r, "") for c in code for r in (c, os.path.realpath(c))})
    return sorted(f for f in found if not f.startswith(roots))

  def convert(self, ctx: ShadeContext, shader: UsdShade.Shader) -> tuple[Material, MeshNeeds]:
    """Material of an MDL shader or a MaterialX surface shader; `converter.ERROR`, reported, when
    its conversion fails.

    Raises:
      sdk.MdlSdkError: a conversion to make without a usable MDL SDK.
    """
    if not self.prepared:
      self.prepared = True
      if self.directory is not None:
        memo.prune(self.directory)
      self._prepare(ctx, bound_shaders(ctx, shader.GetPrim().GetStage()))
    path = _path(shader.GetPrim())
    if path not in self.shadings:
      self._prepare(ctx, [shader])
    shading, record = self.shadings[path]
    self.shadings[path] = shading, LoadReport()
    ctx.report.merge(record)
    if shading.key in self.results:
      ctx.report.count("mdl.cached")
      return self.results[shading.key]
    result = memo.replay(ctx, shader.GetPrim(), self.conversions[shading.key], self.images)
    if result is None:  # a bake's file is gone: the material is made again
      self._make(ctx, [shader])
      result = memo.replay(ctx, shader.GetPrim(), self.conversions[shading.key], self.images)
      assert result is not None, "the converter returns the bakes it makes"
    if shading.key not in self.made:
      ctx.report.count("mdl.disk_cached")
    self.results[shading.key] = result
    return result

  def _prepare(self, ctx: ShadeContext, shaders: list[UsdShade.Shader]) -> None:
    """Reads the shadings of `shaders` and their conversions, the missing ones made."""
    for shader in shaders:
      record = LoadReport(describe=ctx.report.describe)
      self.shadings[_path(shader.GetPrim())] = Shading.of(dataclasses.replace(ctx, report=record), shader), record
    for shader in shaders:  # every root first: a module's search paths are the read's
      for directory in self._shading(shader).roots:
        self.modules.add_root(directory)
    missing: dict[tuple[str, ...], UsdShade.Shader] = {}
    for shader in shaders:
      shading = self._shading(shader)
      if shading.key in self.conversions or shading.key in missing:
        continue
      file = self._file(ctx, shading)
      kept = None if file is None else memo.read(file, self.stats)
      if kept is None:
        missing[shading.key] = shader
      else:
        self.conversions[shading.key] = kept
    if missing:
      self._make(ctx, list(missing.values()))

  def _make(self, ctx: ShadeContext, shaders: list[UsdShade.Shader]) -> None:
    """Has the converter make the conversions of `shaders`."""
    from raywarp.formats.usd.materials.mdl import converter  # noqa: PLC0415  # only for conversions to make

    jobs = [converter.Job(shader=s, shading=self._shading(s), file=self._file(ctx, self._shading(s))) for s in shaders]
    made, texels = converter.convert(ctx, jobs, self.modules, self.stats, self.directory)
    self.conversions |= made
    self.made |= made.keys()
    self.images.texels |= texels

  def _shading(self, shader: UsdShade.Shader) -> Shading:
    """The shading of a prepared shader."""
    return self.shadings[_path(shader.GetPrim())][0]

  def _file(self, ctx: ShadeContext, shading: Shading) -> Path | None:
    """The disk cache file of a shading's conversion (None: no cache)."""
    if self.directory is None:
      return None
    ref = self.modules.module_ref(shading.resolved, shading.authored)
    return memo.path(self.directory, ctx, shading.key, self.modules.paths("" if ref is None else ref.root))


def _path(prim: Usd.Prim) -> Sdf.Path:
  """The path of a shader prim, its prototype's for an instance's."""
  return (prim.GetPrimInPrototype() if prim.IsInstanceProxy() else prim).GetPath()
