"""The image file a texture node names, and UDIM texture sets (`<UDIM>` in its path).

The tiles of a set are found once per stage read.

The set becomes one atlas image (`raywarp.scene.images.decode.UdimSet`: tile 1001 + u + 10 v at
column u, row v from the bottom; one UV scale, no per-tile lookup in the kernels), decoded at build
like any file: 8-bit and float (OpenEXR, Radiance) tiles alike, in the tiles' own pixel type.

Tiles are found from the template the USD resolver resolves (`UdimUtils.ResolveUdimPath`: the
first tile that exists): one directory listing per set on a file system, the resolver's per-tile
probes (`ResolveUdimTilePaths`, 100 per set) inside a package only, where they cost no file
system round trip (a probe per tile is a network round trip on a mounted bucket: 30+ min for a
set of 2.5k UDIM inputs).
"""

from __future__ import annotations

import os
import re
from typing import Final, NamedTuple, final

from pxr import Sdf, Usd, UsdShade

from raywarp.formats.usd import util
from raywarp.formats.usd.materials.context import ShadeContext, UvMatrix, compose_uv, uv_matrix
from raywarp.scene.images import files
from raywarp.scene.images.decode import UdimSet
from raywarp.scene.model.report import LoadReport

# Tiles per UDIM row (1001..1010 on v = 0); valid USD UDIM range (1001..1100); the UDIM token.
_ROW: Final = 10
_FIRST: Final = 1001
_LAST: Final = 1100
_TOKEN: Final = "<UDIM>"


@final
class ImageFile(NamedTuple):
  """The image a texture node reads.

  Attributes:
    path: the resolved file, or the resolved template of a UDIM set; "" when there is none.
    tiles: the UDIM set, read as one atlas.
    attribute: the attribute that authors the file (its color space metadata).
  """

  path: str = ""
  tiles: UdimSet | None = None
  attribute: Usd.Attribute | None = None

  def place(self, uv: UvMatrix) -> UvMatrix:
    """`uv` in the image: scaled to the atlas of a UDIM set."""
    return uv if self.tiles is None else place(self.tiles, uv)


def place(tiles: UdimSet, uv: UvMatrix) -> UvMatrix:
  """`uv` scaled to the atlas of `tiles`."""
  columns, rows = tiles.grid
  return compose_uv(uv_matrix((1.0 / columns, 1.0 / rows)), uv)


def image_file(
  ctx: ShadeContext, node: UsdShade.Shader, fill: tuple[float, float, float, float], report: LoadReport, name: str
) -> ImageFile:
  """The image of `node`'s `file` input; one that does not resolve is reported under `name`.
  `fill`: the empty atlas cells of a UDIM set (of the first node that reads the set)."""
  file = node.GetInput("file")
  if not file:
    return ImageFile()
  value, attr = util.producing(file)
  path = util.asset_path(value)
  if not isinstance(value, Sdf.AssetPath) or attr is None or not is_template(value.path):
    util.report_unresolved(value, node.GetPrim(), report)
    return ImageFile(path, None, attr)
  tiles = find(ctx.udims, value.path, attr, fill)
  if tiles is None:
    report.missing_file(value.path, node.GetPrim())
    return ImageFile("", None, attr)
  report.count(f"{name}.udim")
  return ImageFile(tiles.template, tiles, attr)


def is_template(path: str) -> bool:
  """Whether an authored file path is a UDIM set's template."""
  return bool(UsdShade.UdimUtils.IsUdimIdentifier(path))


def find(
  found: dict[tuple[str, str], UdimSet | None],
  template: str,
  attr: Usd.Attribute,
  fill: tuple[float, float, float, float] = (0.0, 0.0, 0.0, 1.0),
) -> UdimSet | None:
  """The tiles of the UDIM set `template` authored at `attr` (`tile_set`), kept in `found`
  (`ShadeContext.udims`)."""
  layer = template_layer(attr)
  if layer is None:
    return None
  key = (layer.identifier, template)
  if key not in found:
    found[key] = tile_set(template, layer, fill)
  return found[key]


def tile_files(found: dict[tuple[str, str], UdimSet | None]) -> set[str]:
  """Every file that is, or would be once it exists, a tile of the sets in `found` (`find`)."""
  templates = [
    os.path.join(os.path.dirname(layer), template) if tiles is None else tiles.template
    for (layer, template), tiles in found.items()
  ]
  return {t.replace(_TOKEN, str(n)) for t in templates if not files.is_packaged(t) for n in range(_FIRST, _LAST + 1)}


def template_layer(attr: Usd.Attribute, time: util.Time | None = None) -> Sdf.Layer | None:
  """The layer whose authored file value anchors attribute `attr`'s UDIM path (None: none)."""
  t = util.current_time() if time is None else time
  spec = next((s for s in attr.GetPropertyStack(t) if s.HasDefaultValue() or s.HasInfo("timeSamples")), None)
  if spec is None:
    spec = next((s for s in attr.GetPropertyStack(Usd.TimeCode.Default()) if s.HasDefaultValue()), None)
  return spec.layer if spec is not None else None


def tile_set(template: str, layer: Sdf.Layer, fill: tuple[float, float, float, float]) -> UdimSet | None:
  """The tiles of the UDIM set `template` authored in `layer` (None: no tile resolves); `fill`:
  the atlas' empty cells."""
  resolved = UsdShade.UdimUtils.ResolveUdimPath(template, layer)
  if not resolved:
    return None
  if files.is_packaged(resolved):
    pairs = [(path, int(tile)) for path, tile in UsdShade.UdimUtils.ResolveUdimTilePaths(template, layer)]
  else:
    resolved = os.path.normpath(resolved)  # one name per set, however its layers spell the path
    pairs = _listed(resolved)
  found = {((t - _FIRST) % _ROW, (t - _FIRST) // _ROW): path for path, t in pairs if _FIRST <= t <= _LAST}
  if not found:
    return None
  return UdimSet(template=resolved, tiles=tuple(sorted(found.items(), key=lambda kv: (kv[0][1], kv[0][0]))), fill=fill)


def _listed(resolved: str) -> list[tuple[str, int]]:
  """(file, tile) of the files of a resolved template's directory that match it (one listing)."""
  folder, name = os.path.split(resolved)
  head, _, tail = name.partition(_TOKEN)
  pattern = re.compile(re.escape(head) + r"(\d{4})" + re.escape(tail))
  try:
    names = os.listdir(folder)
  except OSError:
    return []
  return [
    (os.path.join(folder, n), t) for n in names if (m := pattern.fullmatch(n)) and _FIRST <= (t := int(m.group(1))) <= _LAST
  ]
