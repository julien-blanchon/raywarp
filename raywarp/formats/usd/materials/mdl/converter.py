"""MDL shaders and MaterialX surfaces -> `memo.Conversion`s, through the NVIDIA MDL SDK. Imported
by the first material of a stage read that the disk cache does not have.

`convert` makes a batch in one SDK session:

1. `_load` (the caller's thread): a MaterialX surface's MDL module generated
   (`formats.usd.materials.materialx`), then every module loaded, its material found and its input
   textures made;
2. `_compile` (a thread pool, one SDK transaction per lane): the material instantiated with its
   authored inputs, compiled and distilled to `transmissive_pbr`;
3. `readers`: the compiled and distilled materials' `Dag`s, the lossy lobes, the dependencies;
4. the bakes the mapping asks for (`surface.plan`), on the pool;
5. `_map`: the canonical material (`surface.material`), kept in the disk cache.

A material whose own conversion fails is reported and becomes `ERROR`, which no authored material
looks like; it is not kept in the disk cache.
"""

from __future__ import annotations

import dataclasses
import gc
import queue
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import TYPE_CHECKING, Final, final

from raywarp._base.threads import process_cores
from raywarp.formats.usd.materials.context import MaterialXError, ShadeContext, Where
from raywarp.formats.usd.materials.mdl import keys, load, memo, modules, sdk
from raywarp.formats.usd.materials.mdl.bake import Bakes, Request, prefetch
from raywarp.formats.usd.materials.mdl.dag import Dag
from raywarp.formats.usd.materials.mdl.shading import Shading
from raywarp.formats.usd.materials.mdl.surface import SHEENS, lossy, material, plan
from raywarp.formats.usd.materials.mdl.values import UnsupportedError
from raywarp.formats.usd.materials.mdl.writer import Writer
from raywarp.formats.usd.materials.select import is_materialx, library
from raywarp.scene.build.builder import SceneBuilder
from raywarp.scene.model.material import Material
from raywarp.scene.model.report import LoadReport

if TYPE_CHECKING:
  from collections.abc import Callable

  from pxr import UsdShade

  from raywarp.formats.usd.materials.mdl import sdk_types as st
  from raywarp.formats.usd.materials.mdl.bake import Stored

# The material of an MDL / MaterialX material whose conversion fails: an unmistakable magenta.
ERROR: Final = Material(base_color=(1.0, 0.0, 1.0), base_metalness=0.0, specular_roughness=0.5, name="<mdl error>")
# The most lanes (threads, each with its own transactions): the SDK's bake_texture is itself
# multithreaded, more lanes oversubscribe the cores.
_MAX_LANES: Final = 8
# The longest error message an MDL report key holds.
_KEY_CHARS: Final = 60
# The failures of one material's conversion (a MaterialX network the library rejects, an MDL
# construct the evaluators cannot represent). An unusable SDK (`sdk.MdlSdkError`) and any other
# exception (a programming error) propagate.
MATERIAL_ERRORS: Final = (MaterialXError, UnsupportedError)

# A compile's result: (compiled, distilled) or the error.
type Compiled = tuple[st.ICompiled_material, st.ICompiled_material] | str


@final
@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class Job:
  """A shader to convert: its shading and the disk cache file of its conversion (None: off)."""

  shader: UsdShade.Shader
  shading: Shading
  file: Path | None


@final
@dataclasses.dataclass(slots=True, kw_only=True)
class _Material:
  """A job underway: what the converter reports and the files it depends on so far.

  Attributes:
    shading: the job's (a MaterialX surface's: its generated module's).
    ref, definition: its loaded module and the DB name of its material (None, "": it failed).
    files: the files of its module and of the modules it imports.
    distilled: the readers of the compiled material, when it has a sheen, and of the distilled one.
  """

  job: Job
  report: LoadReport
  shading: Shading
  deps: set[str] = dataclasses.field(default_factory=set)
  ref: modules.ModuleRef | None = None
  definition: str = ""
  files: frozenset[str] = frozenset()
  distilled: tuple[Dag | None, Dag] | None = None

  @property
  def where(self) -> Where:
    """The shader prim, which the reports name."""
    return self.job.shader.GetPrim()

  def fail(self, key: str) -> None:
    """Reports the error material, for `key`."""
    self.report.drop(f"{key}(error)", self.where)


def convert(
  ctx: ShadeContext, jobs: list[Job], names: modules.Modules, stats: memo.Stats, directory: Path | None
) -> tuple[dict[tuple[str, ...], memo.Conversion], dict[str, Stored]]:
  """The conversions of `jobs`, by results key, and the texels of the bakes they bind, by bake
  key. Both are kept in the disk cache `directory` (None: off).

  Raises:
    sdk.MdlSdkError: without a usable MDL SDK.
  """
  bakes = Bakes(directory, stats)
  with sdk.LOCK, tempfile.TemporaryDirectory(prefix="raywarp_mtlx_") as generated:
    session = load.Session(sdk.api(), names, ctx.udim_sets(), Path(generated))
    try:
      return _convert(ctx, session, jobs, bakes, Path(generated)), _bound(bakes)
    finally:
      bakes.jobs.clear()  # their SDK handles, before the session's scopes
      session.close()


def _convert(
  ctx: ShadeContext, session: load.Session, jobs: list[Job], bakes: Bakes, generated: Path
) -> dict[tuple[str, ...], memo.Conversion]:
  """The conversions of `jobs` in `session` (every SDK handle but the bakes' released on return)."""
  materials = [_Material(job=job, shading=job.shading, report=LoadReport(describe=ctx.report.describe)) for job in jobs]
  materials.sort(key=lambda m: _root(session, m.shading))  # the SDK's search paths change once per root
  for m in materials:
    _guarded(m, lambda m=m: _load(ctx, session, m, generated))
  session.commit()  # the modules and input textures, visible to every lane
  loaded = [m for m in materials if m.ref is not None]
  lanes = max(1, min(_MAX_LANES, process_cores(), len(loaded)))
  # No collection while the lanes run: a SWIG destructor of a handle of one lane's transaction
  # must not run on another lane's thread.
  collected = gc.isenabled()
  gc.disable()
  try:
    with ThreadPoolExecutor(lanes, thread_name_prefix="mdl") as pool:
      work: queue.SimpleQueue[_Material] = queue.SimpleQueue()
      for m in loaded:
        work.put(m)
      compiled = pool.map(lambda lane: _compile_all(session, work, lane, ctx.frame.meters_per_unit), range(lanes))
      for lane, results in enumerate(compiled):
        for m, result in results:
          _guarded(m, lambda m=m, result=result, lane=lane: readers(session, m, result, lane))
      prefetch(ctx, [plan for m in loaded for plan in _plans(ctx, m, bakes)], bakes, pool)
  finally:
    if collected:
      gc.enable()
  return {m.job.shading.key: _map(ctx, m, bakes) for m in materials}


def _guarded(m: _Material, step: Callable[[], None]) -> None:
  """Runs a step of `m`; a failure of the material is reported, its result `ERROR`."""
  try:
    step()
  except MATERIAL_ERRORS as e:
    m.ref, m.distilled = None, None
    m.fail(error_key(e))


def error_key(error: MaterialXError | UnsupportedError) -> str:
  """The report key of a material that failed with `error` (`MATERIAL_ERRORS`): a MaterialX
  error's own key (`mtlx.unknown_node:<id>`), an MDL construct's message, cut."""
  if isinstance(error, MaterialXError):
    return f"mtlx.{error}"
  return f"mdl.unsupported:{str(error)[:_KEY_CHARS]}"


# Load --------------------------------------------------------------------------------------------


def _root(session: load.Session, shading: Shading) -> str:
  """The search root of a shading's module ("" when it has none)."""
  ref = session.modules.module_ref(shading.resolved, shading.authored)
  return "" if ref is None else ref.root


def _generated(ctx: ShadeContext, m: _Material, folder: Path) -> Shading:
  """The shading of the MDL module generated in `folder` for a MaterialX surface.

  Raises:
    MaterialXError: a network the library cannot generate.
  """
  materialx = library(str(m.job.shader.GetShaderId()))
  network = materialx.from_shader(m.job.shader, m.report, udims=ctx.udims)
  out = materialx.generate(network, m.report, m.where)
  m.report.count("mtlx.generated")
  file = str(materialx.module_file(folder, out.source))
  return Shading(key=m.shading.key, authored=file, resolved=file, name=materialx.MATERIAL, inputs=out.inputs)


def _load(ctx: ShadeContext, session: load.Session, m: _Material, generated: Path) -> None:
  """Loads the module of `m`, finds its material and makes its input textures (names only: no SDK
  handle survives the commit that makes them visible to the lanes)."""
  if is_materialx(m.job.shader):
    m.shading = _generated(ctx, m, generated)
  authored, resolved, name = m.shading.authored, m.shading.resolved, m.shading.name
  if "://" in authored and not resolved:  # not fetched: an https module is not loaded from the network
    scheme, _, rest = authored.partition("://")
    m.report.missing_file(authored, m.where)
    m.fail(f"mdl.url_module:{scheme}://{rest.split('/', 1)[0]}(not fetched)")
    return
  ref = session.modules.module_ref(resolved, authored)
  if ref is None:
    m.fail(f"mdl.unresolved_module:{authored or '?'}")
    return
  module, err = session.load(ref)
  if module is None:  # the read depends on the files the module would be found at
    m.deps |= {ref.file} if ref.file else set(session.modules.candidates(ref))
    if not ref.file and not any(session.modules.file_ids(session.modules.candidates(ref))):
      m.report.missing_file(authored, m.where)
    m.fail(f"mdl.load_failed:{name}({err[:_KEY_CHARS]})")
    return
  filename = module.get_filename()
  found = session.files(ref.root, module) | set(session.modules.candidates(ref, filename))
  if err:
    m.report.drop(f"mdl.{err.replace(' ', '_')}", m.where)
    found |= modules.resources(filename)
  # A generated module is named by its content, which the results key holds.
  m.files = frozenset(f for f in found if Path(f).parent != generated)
  m.deps |= m.files
  _report_origin(session, m, ref, filename)
  definition = load.definition_name(module, name)
  fn = None if definition is None else load.definition(session, ref, definition)
  if definition is None or fn is None:
    m.fail(f"mdl.unknown_material:{name}")
    return
  skipped, zeroed = load.prepare_inputs(session, ref, fn, m.shading.inputs)
  for input_name in skipped:
    m.report.drop(f"mdl.input:{input_name}", m.where)
  for path in {getattr(i.value, "resolvedPath", "") for i in m.shading.inputs if i.name in skipped}:
    if path in session.undecodable.values():
      m.deps.add(path)  # read again once the file is repaired
      m.report.unreadable_file(path, f"does not decode (a texture of {m.where})")
  for parameter in zeroed:
    m.report.approx(f"mdl.parameter_without_default:{parameter}(default-constructed)", m.where)
  m.ref, m.definition = ref, definition


def _report_origin(session: load.Session, m: _Material, ref: modules.ModuleRef, filename: str) -> None:
  """Reports a module found in raywarp's library (the stage does not ship it) or in another file
  than the one the stage names (a module of the same name found first), and `::nvidia::` modules
  from outside the SDK's and raywarp's libraries (a stage that ships its own copy shadows the
  distiller's support modules)."""
  if filename and modules.LIBRARY in Path(filename).parents:
    m.report.approx(f"mdl.library_module:{Path(filename).name}(raywarp's copy)", m.where)
  elif ref.file and filename and len(set(session.modules.file_ids([filename, ref.file]))) > 1:
    m.report.approx(f"mdl.module_shadowed:{ref.name}", m.where)
  for f in sorted(m.files):
    if Path(f).parent.name == "nvidia" and f.endswith(".mdl") and not f.startswith((str(modules.LIBRARY), modules.SDK_ROOT)):
      m.report.approx(f"mdl.nvidia_module_shadowed:{Path(f).name}", m.where)


# Compile and read --------------------------------------------------------------------------------


def _compile_all(
  session: load.Session, work: queue.SimpleQueue[_Material], lane: int, meters_per_unit: float
) -> list[tuple[_Material, Compiled]]:
  """The compiles of the queued materials this lane takes."""
  out: list[tuple[_Material, Compiled]] = []
  while True:
    try:
      m = work.get_nowait()
    except queue.Empty:
      return out
    out.append((m, _compile(session, m, lane, meters_per_unit)))


def _compile(session: load.Session, m: _Material, lane: int, meters_per_unit: float) -> Compiled:
  """(the material instance-compiled, and distilled), or the error: SDK calls in lane `lane`'s
  transaction only."""
  fn = None if m.ref is None else load.definition(session, m.ref, m.definition, lane)
  if m.ref is None or fn is None:
    return "definition not found"
  args = load.arguments(session, m.ref, fn, m.shading.inputs, lane).args
  compiled = load.compile_material(session, fn, args, meters_per_unit)
  if isinstance(compiled, str):
    return compiled
  distilled = load.distill(session.api, compiled)
  return distilled if isinstance(distilled, str) else (compiled, distilled)


def readers(session: load.Session, m: _Material, result: Compiled, lane: int) -> None:
  """The `Dag`s of a compile's result, its lossy lobes reported, its textures' files among the
  dependencies."""
  if isinstance(result, str) or m.ref is None:
    m.fail(f"mdl.compile_failed:{m.shading.name}({str(result)[:_KEY_CHARS]})")
    return
  tr = session.transaction(m.ref.root, lane)
  known = session.textures, session.unit_normals
  original, dag = (Dag(session.api, tr, r, *known, udims=session.udims, lane=lane, modules=m.files) for r in result)
  found = lossy(original)
  for node in sorted(found):
    m.report.approx(f"mdl.distilled:{node}", m.where)
  m.deps |= keys.files(original)  # the distilled material reads a subset of its textures
  m.distilled = (original if SHEENS & found.keys() else None, dag)


# Map ---------------------------------------------------------------------------------------------


def _writers(ctx: ShadeContext, m: _Material, distilled: tuple[Dag | None, Dag], bakes: Bakes) -> tuple[Writer, Writer | None]:
  """The writers of the distilled material and of the compiled one (None: no sheen), on a scene of
  their own."""
  scratch = SceneBuilder()
  scratch.report = m.report
  own = dataclasses.replace(ctx, builder=scratch, report=m.report)
  original, dag = distilled
  return Writer(own, dag, m.where, bakes), None if original is None else Writer(own, original, m.where, bakes)


def _plans(ctx: ShadeContext, m: _Material, bakes: Bakes) -> list[tuple[Dag, list[Request]]]:
  """The bakes the mapping of `m` will ask for."""
  if m.distilled is None:
    return []
  writer, sheen = _writers(ctx, m, m.distilled, bakes)
  try:
    requests, sheen_requests = plan(writer, sheen=sheen)
  except MATERIAL_ERRORS:  # the mapping meets it again, and reports it
    return []
  return [(writer.dag, requests), *([] if sheen is None else [(sheen.dag, sheen_requests)])]


def _map(ctx: ShadeContext, m: _Material, bakes: Bakes) -> memo.Conversion:
  """The conversion of a material read (kept in the disk cache), `ERROR` of one that failed."""
  mat, writer = ERROR, None
  if m.distilled is not None:
    writer, sheen = _writers(ctx, m, m.distilled, bakes)
    try:
      mat = material(writer, sheen=sheen)
      m.report.count("mdl.distilled")
    except MATERIAL_ERRORS as e:
      writer = None
      m.fail(error_key(e))
  deps = [bakes.stats.of(file) for file in sorted(m.deps)]
  if writer is None:
    return memo.Conversion(material=ERROR, report=m.report, deps=deps)
  out = memo.Conversion(material=mat, uv=writer.needs(), ops=tuple(writer.ops), report=m.report, deps=deps)
  if m.job.file is not None and writer.kept:
    memo.save(m.job.file, out)
  return out


def _bound(bakes: Bakes) -> dict[str, Stored]:
  """The texels made, by bake key."""
  return {key: baked.texels for key, baked in bakes.made.items() if baked.texels is not None}
