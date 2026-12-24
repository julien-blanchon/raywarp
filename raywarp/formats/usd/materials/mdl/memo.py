"""A disk cache of MDL conversions: a material read again from unchanged files needs neither the
MDL SDK nor MaterialX.

A `Conversion` holds the canonical material (its texture ids are indices into its texture ops), the
mesh UV sets it reads, its texture ops (a file bound as is, or a bake), its report entries and the
files it was made from with their stats. The converter makes one, `replay` adds its material to a
scene, and `<cache>/mdl/conv-<code>/<key>.json` keeps it. The key: the converter's code and MDL
library (`shading.CODE`), the SDK version and distiller target, the shader's results key (module,
material, authored inputs), the stage frame, the texture size limit and the module's search paths.
An entry whose files changed is a miss.
"""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import json
import os
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Final, final

import numpy as np

from raywarp._base.named import construct_named
from raywarp.cache.code_version import code_version
from raywarp.cache.paths import write_atomic
from raywarp.formats.usd.materials.context import MeshNeeds, ShadeContext, Where
from raywarp.formats.usd.materials.mdl import sdk
from raywarp.formats.usd.materials.mdl.shading import CODE, TARGET
from raywarp.scene.images import files
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.model.material import Material, OpenPbrExtras, RaywarpExt
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.types import AlphaMode, ImageId, Json, Slot, TextureId, TextureRef, Wrap

if TYPE_CHECKING:
  from raywarp.formats.usd.materials.mdl.bake import Stored

# A texture op: ("file", path, slot, colorspace or "", wrap u, wrap v) or ("baked", the bake's
# key, transfer, colorspace, peak).
type TextureOp = tuple[str | int | float, ...]
_REPEAT: Final = (int(Wrap.REPEAT), int(Wrap.REPEAT))
# Days a code version's entries may go unused before a read of another version removes them.
_STALE_DAYS: Final = 7


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Conversion:
  """A material converted, apart from any scene.

  Attributes:
    material: the canonical material; its texture ids index `ops`.
    uv: the mesh UV primvars it reads.
    ops: its textures.
    report: what the conversion reported.
    deps: [file, mtime_ns, size, ctime_ns] of the files it was made from (`Stats`).
  """

  material: Material
  uv: tuple[str, ...] = ()
  ops: tuple[TextureOp, ...] = ()
  report: LoadReport
  deps: list[list[Json]]


def bake_file(directory: Path, key: str) -> Path:
  """The disk cache file of bake `key`."""
  return directory / "mdl" / f"{key}.npy"


def _code() -> str:
  """What every conversion depends on: its code, the SDK's version and the distiller target."""
  text = "|".join((code_version(*CODE), sdk.version(), TARGET))
  return hashlib.sha256(text.encode()).hexdigest()[:16]


def path(directory: Path, ctx: ShadeContext, shading_key: tuple[str, ...], paths: tuple[str, ...]) -> Path:
  """The entry file of a conversion on module search paths `paths` (under its code's directory: a
  code change leaves the old entries apart)."""
  frame = [ctx.frame.meters_per_unit, np.asarray(ctx.frame.stage_from_scene).round(9).tolist()]
  text = json.dumps([shading_key, frame, ctx.max_texture_size, paths])
  return directory / "mdl" / f"conv-{_code()}" / f"{hashlib.sha256(text.encode()).hexdigest()}.json"


def prune(directory: Path) -> None:
  """Removes the conversion entries of other code versions left unused for `_STALE_DAYS` (a
  directory per code version: another tree or an older build may still read its own) and the
  baked `.npy` / `.nonfinite` files unused for as long."""
  cutoff = time.time() - _STALE_DAYS * 86400
  current = f"conv-{_code()}"
  with contextlib.suppress(OSError):
    for d in (directory / "mdl").glob("conv-*"):
      if d.name != current and d.stat().st_mtime < cutoff:
        shutil.rmtree(d, ignore_errors=True)
  # Stale baked texture `.npy` arrays and `.nonfinite` markers under `<cache>/mdl/`.
  for pattern in ("*.npy", "*.nonfinite"):
    for f in (directory / "mdl").glob(pattern):
      with contextlib.suppress(OSError):
        if f.stat().st_mtime < cutoff:
          f.unlink()


def save(file: Path, conversion: Conversion) -> None:
  """Writes `conversion` to `file` (a cache that cannot be written is warned about)."""
  # Prim paths are the stage's: the replay names its own.
  record = conversion.report.to_dict() | {"examples": {}, "missing": dict.fromkeys(conversion.report.missing, "")}
  data = {
    "material": _material(conversion.material),
    "uv": conversion.uv,
    "ops": conversion.ops,
    "report": record,
    "deps": conversion.deps,
  }
  text = json.dumps(data).encode()
  write_atomic(file, lambda f: f.write(text), "MDL conversion cache")


def read(file: Path, stats: Stats) -> Conversion | None:
  """The conversion at `file` when its files are unchanged, else None (no entry, or one that is
  malformed)."""
  try:
    data = _dict(json.loads(file.read_text()))
    deps = [_list(d) for d in _list(data["deps"])]
    if any(stats.of(str(d[0])) != d for d in deps):
      return None
    return Conversion(
      material=_unmaterial(data["material"]),
      uv=tuple(str(u) for u in _list(data["uv"])),
      ops=tuple(tuple(x if isinstance(x, (int, float)) else str(x) for x in _list(op)) for op in _list(data["ops"])),
      report=LoadReport.from_dict(_dict(data["report"])),
      deps=deps,
    )
  except (OSError, KeyError, IndexError, TypeError, ValueError):
    return None


def replay(ctx: ShadeContext, prim: Where, conversion: Conversion, images: Images) -> tuple[Material, MeshNeeds] | None:
  """The material of `conversion`, its textures added to the scene of `ctx` and its report entries
  to the read's, at `prim`; None (nothing added) when a bake's file is gone or unreadable."""
  baked = [op for op in conversion.ops if op[0] == "baked"]
  try:
    for _, key, transfer, _, peak in baked:
      images.add(ctx, str(key), str(transfer), float(peak))
  except (OSError, ValueError, EOFError):
    return None
  ids: list[TextureId] = []
  udims = ctx.udim_sets()
  for op in conversion.ops:
    if op[0] == "baked":
      ids.append(ctx.builder.add_texture(images.ids[str(op[1])], colorspace=ColorSpace(str(op[3])), wrap=_REPEAT))
      continue
    _, name, slot, space, wrap_u, wrap_v = op
    file, colorspace = str(name), ColorSpace(str(space)) if space else None
    ids.append(ctx.texture(file, Slot(int(slot)), colorspace, (int(wrap_u), int(wrap_v)), image=udims.get(file)))
  mat = conversion.material
  extras = mat.extras
  if extras is not None:
    extras = dataclasses.replace(extras, textures=tuple((name, _placed(ref, ids)) for name, ref in extras.textures))
  mat = dataclasses.replace(mat, textures=tuple((slot, _placed(ref, ids)) for slot, ref in mat.textures), extras=extras)
  for path in conversion.report.missing:
    ctx.report.missing.setdefault(path, ctx.report.describe(prim))
  # The example is the prim read now, not the one of the same shading that was converted.
  for name in (*conversion.report.dropped, *conversion.report.approximated):
    ctx.report.examples.setdefault(name, ctx.report.describe(prim))
  ctx.report.merge(conversion.report)
  return mat, MeshNeeds(conversion.uv)


def _placed(ref: TextureRef, ids: list[TextureId]) -> TextureRef:
  """`ref`, to an op's index, as a reference to the scene's texture."""
  return dataclasses.replace(ref, texture=ids[ref.texture])


@final
@dataclasses.dataclass(slots=True)
class Images:
  """The bakes a read adds to its scene: the disk cache directory (None: off), the texels the
  converter just made and the scene's images, by bake key."""

  directory: Path | None
  texels: dict[str, Stored] = dataclasses.field(default_factory=dict)
  ids: dict[str, ImageId] = dataclasses.field(default_factory=dict)

  def add(self, ctx: ShadeContext, key: str, transfer: str, peak: float) -> None:
    """Adds bake `key` to the scene, once: its texels, an emission's divided by its `peak`.

    Raises:
      OSError, ValueError, EOFError: when its file is gone or unreadable.
    """
    if key in self.ids:
      return
    texels = self.texels.pop(key, None)
    if texels is None:
      if self.directory is None:
        raise FileNotFoundError(key)
      file = bake_file(self.directory, key)
      texels = np.load(file)
      with contextlib.suppress(OSError):
        os.utime(file)  # in use: `prune` removes the bakes unused for a week
    if peak not in (0.0, 1.0):
      texels = np.asarray(texels / peak, np.float32)
    self.ids[key] = ctx.builder.add_image(texels, transfer="srgb" if transfer == "srgb" else "linear")


@final
@dataclasses.dataclass(slots=True)
class Stats:
  """The file stats of one stage read, each file's taken once (its entries share modules and
  textures; a stat on a network mount costs milliseconds)."""

  taken: dict[str, list[Json]] = dataclasses.field(default_factory=dict)

  def of(self, file: str) -> list[Json]:
    """[file, mtime_ns, size, ctime_ns] of a file (a packaged one: its package's); -1s when
    missing (a would-be module or resource: one appearing later is a change)."""
    if file not in self.taken:
      try:
        st = Path(files.container(file)).stat()
        self.taken[file] = [file, st.st_mtime_ns, st.st_size, st.st_ctime_ns]
      except OSError:
        self.taken[file] = [file, -1, -1, -1]
    return self.taken[file]


def _ref(ref: TextureRef) -> dict[str, Json]:
  """A TextureRef as JSON."""
  return {"op": int(ref.texture), "channel": ref.channel, "scale": list(ref.scale), "bias": list(ref.bias),
          "uv_xform": [list(r) for r in ref.uv_xform], "uv_set": ref.uv_set}  # fmt: skip


def _unref(data: Json) -> TextureRef:
  """`_ref`'s inverse."""
  d = _dict(data)
  (s0, s1, s2, s3), (b0, b1, b2, b3) = _floats(d["scale"]), _floats(d["bias"])
  (a, b, c), (e, f, g) = _floats(_at(d["uv_xform"], 0)), _floats(_at(d["uv_xform"], 1))
  return TextureRef(TextureId(int(str(d["op"]))), channel=int(str(d["channel"])), scale=(s0, s1, s2, s3),
                    bias=(b0, b1, b2, b3), uv_xform=((a, b, c), (e, f, g)), uv_set=int(str(d["uv_set"])))  # fmt: skip


def _material(mat: Material) -> dict[str, object]:
  """A Material as JSON-serialisable values (enums as their values)."""
  out: dict[str, object] = {**dataclasses.asdict(mat)}
  out["textures"] = [[int(s), _ref(r)] for s, r in mat.textures]
  extras = out["extras"]
  if mat.extras is not None and isinstance(extras, dict):
    extras["textures"] = [[n, _ref(r)] for n, r in mat.extras.textures]
  return out


def _unmaterial(data: Json) -> Material:
  """`_material`'s inverse."""
  d = _dict(data)
  plain = {k: _tuples(v) for k, v in d.items() if k not in ("textures", "ext", "extras")}
  ext: dict[str, object] = {k: _tuples(v) for k, v in _dict(d["ext"]).items()}
  ext["alpha_mode"] = AlphaMode(int(str(ext["alpha_mode"])))
  extras = None
  if d["extras"] is not None:
    e = _dict(d["extras"])
    refs = tuple((str(_at(t, 0)), _unref(_at(t, 1))) for t in _list(e["textures"]))
    extras = construct_named(OpenPbrExtras, {k: _tuples(v) for k, v in e.items() if k != "textures"}, textures=refs)
  textures = tuple((Slot(int(str(_at(t, 0)))), _unref(_at(t, 1))) for t in _list(d["textures"]))
  return construct_named(Material, plain, textures=textures, extras=extras, ext=construct_named(RaywarpExt, ext))


def _tuples(v: Json) -> object:
  """Lists back as tuples (recursively)."""
  return tuple(_tuples(x) for x in v) if isinstance(v, list) else v


def _floats(v: Json) -> tuple[float, ...]:
  """A JSON list of numbers as floats."""
  return tuple(float(str(x)) for x in _list(v))


def _list(v: Json) -> list[Json]:
  """`v` as a list ([] otherwise)."""
  return v if isinstance(v, list) else []


def _dict(v: Json) -> dict[str, Json]:
  """`v` as a dict ({} otherwise)."""
  return v if isinstance(v, dict) else {}


def _at(v: Json, i: int) -> Json:
  """Element `i` of a JSON list."""
  return _list(v)[i]
