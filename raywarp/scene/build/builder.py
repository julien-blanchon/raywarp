"""SceneBuilder: what adapters and tests fill with meshes, images, materials, instances and lights
to make a `Scene`.

Format-neutral (numpy only): the USD and Newton adapters and the tests use it. Every `add_*`
validates its values (`checks`: finite, in range, ids of rows added before) and fails there with
a clear message. Meshes are deduplicated by content hash (`mesh_pool`), images by (source, size
cap, transfer), textures by (image, color space, wrap) and materials by value. `build` decodes the
images on a thread pool straight into the texel blob (in memory, or in the `.rayw` file).
"""

from __future__ import annotations

import dataclasses
import functools
import os
from collections.abc import Callable, Sequence
from typing import Final, Literal, Unpack, final

import numpy as np
import numpy.typing as npt

from raywarp.scene.build import displacement
from raywarp.scene.build.image_pool import ImagePool
from raywarp.scene.build.instance_pool import InstancePool, InstanceShape
from raywarp.scene.build.mesh_pool import MeshAttributes, MeshPool
from raywarp.scene.images import blob, mips
from raywarp.scene.images import decode as imaging
from raywarp.scene.images.colorspace import ColorSpace, code, texel_transfer, texture_space
from raywarp.scene.images.mips import Transfer, is_cutout
from raywarp.scene.lighting import checks as light_checks
from raywarp.scene.model import checks, geometry, lights, rayw
from raywarp.scene.model.lights import Cameras, Environments, Lights
from raywarp.scene.model.material import Displacement, Material, OpenPbrExtras
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.table import record_columns
from raywarp.scene.model.tables import Images, MaterialExtras, Materials, Textures
from raywarp.scene.model.types import (
  NO_MATERIAL,
  NO_MESH,
  NO_TEXTURE,
  AlphaMode,
  Array,
  Camera,
  CameraId,
  Column,
  EnvironmentId,
  ImageId,
  InstanceFlags,
  InstanceId,
  InstanceKind,
  Json,
  LightId,
  MaterialId,
  MeshId,
  Slot,
  Texels,
  TextureId,
  TextureRef,
  Wrap,
)
from raywarp.scene.model.xform import XformLike, as_xform

# `Scene.meta` entry of a scene built to a file: each image's `ImagePool.source_digests`.
_SOURCES: Final = "image_sources"
# Its key of the digest of the meshes as they were added (`MeshPool.digest`).
_MESHES: Final = "mesh_digest"
# The fourth row of an affine transform.
_AFFINE_ROW: Final = np.array([0.0, 0.0, 0.0, 1.0])
# The files an error lists.
_NAMED: Final = 20
# What the source names but the scene cannot have (a file that is not there or does not decode, a
# shape that is not drawn): an error, or an entry of the load report.
type MissingFiles = Literal["raise", "report"]


def _files_message(report: LoadReport, files: list[str], what: str) -> str:
  """The error of a scene that names `files` (a line each) that `what`."""
  count = len(files)
  if len(files) > _NAMED:
    files[_NAMED:] = [f"  ... and {len(files) - _NAMED} more"]
  return "\n".join(
    [
      f"{report.source or 'the scene'} names {count} file(s) that {what}:",
      *files,
      'Fix them, or load it without them: options=rw.SceneOptions(missing_files="report")',
    ]
  )


@final
class SceneBuilder:
  """Host-side scene assembly; `build()` returns the `Scene`.

  Attributes:
    report: load report shared with the adapter filling the builder.
    meta: metadata stored with the scene (and in its cache file).
    dependencies: the files the scene is read from (missing ones included); an adapter adds its
      own (layers, modules), the builder the image files.
    displacement_options: the limits of the displacement preparation at `build`.
    missing_files: whether `build` raises for a file the scene names but that is not there or does
      not decode.
  """

  def __init__(
    self,
    report: LoadReport | None = None,
    *,
    displacement_options: displacement.DisplacementOptions | None = None,
    missing_files: MissingFiles = "raise",
  ) -> None:
    """An empty builder recording into `report` (a new one by default)."""
    self.report = LoadReport() if report is None else report
    self.meta: dict[str, Json] = {}
    self.dependencies: set[str] = set()
    self.displacement_options = displacement.DisplacementOptions() if displacement_options is None else displacement_options
    self.missing_files: MissingFiles = missing_files
    self._meshes = MeshPool()
    self._images = ImagePool(self.report, self.dependencies)
    # (image, color space code, wrap s, wrap t) of each texture.
    self._textures: list[tuple[ImageId, int, int, int]] = []
    self._texture_keys: dict[tuple[ImageId, int, int, int], TextureId] = {}
    self._materials: list[Material] = []
    self._material_keys: dict[Material, MaterialId] = {}
    self._instances = InstancePool()
    self._lights: list[lights.Light] = []
    self._light_bodies: list[int] = []  # `Instances.bodies` index of each light's body (-1: static)
    self._envs: list[lights.EnvironmentLight] = []
    self._cameras: list[tuple[str, Camera]] = []

  # Meshes ---------------------------------------------------------------------------------------

  def add_mesh(self, points: npt.ArrayLike, tris: npt.ArrayLike, **attributes: Unpack[MeshAttributes]) -> MeshId:
    """Adds a triangle mesh (deduplicated by content); returns its mesh id.

    Args:
      points: (V, 3) finite vertex positions (local frame).
      tris: (T, 3) vertex indices, counter-clockwise front faces; at least one triangle.
      **attributes: normals, UVs, second UV set, vertex colors (`mesh_pool.MeshAttributes`).

    Raises:
      ValueError: for a mesh without triangles, non-finite values or out-of-range indices.
    """
    (mesh,) = self._meshes.add(points, tris, attributes, report=self.report)
    if mesh == NO_MESH:
      raise ValueError("add_mesh: a mesh needs at least one triangle (add_mesh_parts allows empty parts)")
    return mesh

  def add_mesh_parts(
    self,
    points: npt.ArrayLike,
    tris: npt.ArrayLike,
    *,
    tri_part: npt.ArrayLike | None = None,
    nparts: int = 1,
    **attributes: Unpack[MeshAttributes],
  ) -> list[MeshId]:
    """Adds a mesh split into `nparts` meshes by `tri_part` (per-face materials).

    The parts share one vertex / normal / UV / color range; each gets its own triangle range.
    Returns one mesh id per part (NO_MESH for a part without triangles). Attributes as `add_mesh`.
    Without `tri_part`, all triangles belong to part 0 and the remaining parts are empty.

    Raises:
      ValueError: for `nparts` below 1, a `tri_part` outside [0, nparts), non-finite values or
        out-of-range indices.
    """
    if nparts < 1:
      raise ValueError(f"add_mesh_parts: nparts must be at least 1, got {nparts}")
    return self._meshes.add(points, tris, attributes, report=self.report, tri_part=tri_part, nparts=nparts)

  # Images, textures, materials ----------------------------------------------------------------

  def add_image(
    self,
    source: str | os.PathLike[str] | Array | imaging.UdimSet,
    *,
    max_size: int | None = None,
    transfer: Transfer = "srgb",
  ) -> ImageId:
    """Registers an image (decoded at `build`); returns its id, NO_IMAGE if the file (a UDIM
    set: any tile) is unusable.

    Keyed by its 8-bit `transfer` too ("linear", "srgb" or a pure gamma's exponent): mips filter
    in linear space. An array is (h, w) or (h, w, 1-4) uint8 or floating point (finite), at
    least 1 x 1. A UDIM set (`images.decode.UdimSet`) is one atlas of its tiles, `max_size`
    capping the whole atlas.

    Raises:
      ValueError: for a `max_size` below 1 or an array of another shape, dtype or a NaN / inf.
    """
    mips.check_transfer(transfer, "add_image")
    return self._images.add(source, max_size=max_size, transfer=transfer)

  def add_derived_image(self, derived: imaging.Derived) -> ImageId:
    """Registers an image computed at build time from image files (`images.Derived`); returns its
    id, NO_IMAGE if a source file is missing or unsupported (reported).

    Raises:
      ValueError: for a source that is not an image file (an array or a derived image).
    """
    return self._images.add_derived(derived)

  def add_texture(
    self,
    image: str | os.PathLike[str] | Array | imaging.UdimSet | ImageId,
    *,
    colorspace: ColorSpace | str = ColorSpace.SRGB_REC709,
    wrap: tuple[int | str, int | str] = (Wrap.REPEAT, Wrap.REPEAT),
    max_size: int | None = None,
  ) -> TextureId:
    """A sampler over an image (a path, an array, a UDIM set or an `add_image` id); NO_TEXTURE if
    unusable.

    Raises:
      ValueError: for an unknown color space or wrap mode, a wrap that is not an (s, t) pair, an
        image id not added (-1 gives NO_TEXTURE) or a bad `max_size` / array (`add_image`).
    """
    cs = texture_space(colorspace, where="add_texture")
    if isinstance(wrap, str | int) or len(wrap) != 2:  # (s, t)
      raise ValueError(f"add_texture: wrap is the (s, t) pair of wrap modes, got {wrap!r}")
    ws, wt = (checks.named("wrap", w, Wrap, where="add_texture") for w in wrap)
    if isinstance(image, (int, np.integer)):
      image_id = ImageId(checks.index("image", image, len(self._images), where="add_texture"))
    else:
      image_id = self.add_image(image, max_size=max_size, transfer=texel_transfer(cs))
    if image_id < 0:
      return NO_TEXTURE
    key = (image_id, code(cs), int(ws), int(wt))
    if key not in self._texture_keys:
      self._texture_keys[key] = TextureId(len(self._textures))
      self._textures.append(key)
    return self._texture_keys[key]

  def add_material(self, material: Material) -> MaterialId:
    """Adds an OpenPBR material (deduped by value, its `name` included: two source materials of
    equal values stay two rows, so a per-material write by name reaches only its own instances;
    all-default extras become None); returns its id.

    Raises:
      ValueError: for a value out of its range or a texture not added (`checks.material`).
    """
    if material.displacement is not None:
      checks.material(material, len(self._textures))
      amount = material.displacement.amount
      if isinstance(amount, TextureRef) and amount.scale[amount.channel] == 0.0:
        amount = amount.bias[amount.channel]
      material = dataclasses.replace(material, displacement=None if amount == 0.0 else Displacement(amount=amount))
    if material.extras == OpenPbrExtras():  # no extras: one table row less, dedup with `extras=None`
      material = dataclasses.replace(material, extras=None)
    try:
      hash(material)
    except TypeError:  # a list / array where a tuple goes: the check names the field
      checks.material(material, len(self._textures))
      raise
    if material not in self._material_keys:
      checks.material(material, len(self._textures))
      self._material_keys[material] = MaterialId(len(self._materials))
      self._materials.append(material)
    return self._material_keys[material]

  @property
  def materials(self) -> tuple[Material, ...]:
    """The materials added so far (material id = index)."""
    return tuple(self._materials)

  def material(self, material: MaterialId) -> Material:
    """Material `material` (an id `add_material` returned), without copying the list.

    Raises:
      ValueError: for an id not added (NO_MATERIAL included).
    """
    return self._materials[checks.index("material", material, len(self._materials), where="material", optional=False)]

  # Instances, lights, environments, cameras ----------------------------------------------------

  def add_instance(  # noqa: PLR0913 (keyword-only instance columns)
    self,
    kind: int | str,
    *,
    mesh: MeshId = NO_MESH,
    material: MaterialId = NO_MATERIAL,
    size: Sequence[float] = (0.0, 0.0, 0.0),
    xform: XformLike = None,
    color: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    flags: int = InstanceFlags.DEFAULT,
    segment: int | None = None,
    path: str | None = None,
    body: str | None = None,
    source: int = -1,
    label: str | None = None,
  ) -> InstanceId:
    """Adds one instance; returns its index. `segment` defaults to the instance index; `source` is
    its id in what the adapter binds (`Instances.source`: a Newton shape; -1 none); `label` its
    semantic class (`Instances.label`). `xform` is None (identity), (3, 4) or homogeneous (4, 4),
    never a batch. A fourth row must be (0, 0, 0, 1). Validated as `add_instances`."""
    return InstanceId(
      self.add_instances(
        kind,
        xforms=as_xform(xform)[None],
        mesh=mesh,
        material=material,
        size=size,
        color=color,
        flags=flags,
        segment=segment,
        paths=None if path is None else [path],
        body=body,
        source=source,
        labels=None if label is None else [label],
      ).start
    )

  def _instance_kind(self, kind: int | str, mesh: MeshId, material: MaterialId) -> InstanceKind:
    """The validated kind of instances of `mesh` (required by mesh instances) and `material`.

    Raises:
      ValueError: for an unknown kind, or a mesh / material id not added.
    """
    k = checks.named("kind", kind, InstanceKind, where="add_instances")
    where = f"add_instances {k.name.lower()}"
    checks.index("mesh", mesh, len(self._meshes), where=where, optional=k != InstanceKind.MESH)
    checks.index("material", material, len(self._materials), where=where)
    return k

  def add_instances(  # noqa: PLR0913 (keyword-only instance columns)
    self,
    kind: int | str,
    *,
    xforms: npt.ArrayLike,
    mesh: MeshId = NO_MESH,
    material: MaterialId = NO_MATERIAL,
    size: Sequence[float] = (0.0, 0.0, 0.0),
    color: Sequence[float] = (1.0, 1.0, 1.0, 1.0),
    flags: int = InstanceFlags.DEFAULT,
    segment: int | None = None,
    paths: Sequence[str] | None = None,
    body: str | None = None,
    source: int = -1,
    labels: Sequence[str] | None = None,
  ) -> range:
    """Adds N instances of one shape at `xforms` (N, 3|4, 4) (vectorised PointInstancer path);
    `labels`: each one's semantic class ("" or None: none). Fourth rows must be (0, 0, 0, 1).

    Raises:
      ValueError: for an unknown kind or flag, a mesh instance without a mesh, a mesh / material
        id not added, transforms with another shape, non-affine or non-finite float32 values,
        a negative or non-finite size or color, a `segment` / `source` below -1, or
        `paths` / `labels` not holding one entry per instance.
    """
    shape = self._instance_shape(kind, mesh, material, size, color, flags, segment, source)
    stored = self._stored_xforms(xforms, shape)
    return self._instances.add([shape], [len(stored)], stored, paths=paths, bodies=[body], labels=labels)

  def add_shapes(
    self,
    shapes: Sequence[tuple[InstanceKind, MeshId, MaterialId, tuple[float, float, float], int]],
    counts: Sequence[int],
    xforms: Array,
    *,
    paths: Sequence[str],
    bodies: Sequence[str | None],
    labels: Sequence[str] | None,
  ) -> range:
    """Adds many shapes at once, checked together: `counts[i]` instances of `shapes[i]` (kind, mesh,
    material, size, flags) on body `bodies[i]`; `xforms`, `paths` and `labels` list the instances of
    every shape in turn. The same instances as one `add_instances` per shape.

    Raises:
      ValueError: as `add_instances`.
    """
    checked = {
      shape: self._instance_shape(kind, mesh, material, size, (1.0, 1.0, 1.0, 1.0), flags, None, -1)
      for shape in dict.fromkeys(shapes)
      for kind, mesh, material, size, flags in (shape,)
    }
    rows = [checked[shape] for shape in shapes]
    try:
      stored = self._stored_xforms(xforms, rows[0])
    except ValueError:  # named by the first shape it is wrong for
      for row, first, count in zip(rows, np.cumsum([0, *counts]).tolist(), counts, strict=False):
        self._stored_xforms(xforms[first : first + count], row)
      raise
    return self._instances.add(rows, counts, stored, paths=paths, bodies=bodies, labels=labels)

  def _instance_shape(  # noqa: PLR0913, PLR0917  # the columns
    self,
    kind: int | str,
    mesh: MeshId,
    material: MaterialId,
    size: Sequence[float],
    color: Sequence[float],
    flags: int,
    segment: int | None,
    source: int,
  ) -> InstanceShape:
    """The validated values instances share (`add_instances`)."""
    k = self._instance_kind(kind, mesh, material)
    where = f"add_instances {k.name.lower()}"
    for name, value in (("segment", -1 if segment is None else segment), ("source", source)):
      checks.in_range(name, value, where, low=-1)
    return InstanceShape(
      kind=k,
      mesh=mesh,
      material=material,
      size=checks.color("size", size, where),
      color=checks.color("color", color, where, size=4),
      flags=checks.flags("flags", flags, InstanceFlags, where=where),
      segment=segment,
      source=source,
    )

  @staticmethod
  def _stored_xforms(xforms: npt.ArrayLike, shape: InstanceShape) -> np.ndarray[[int, 3, 4], np.dtype[np.float32]]:
    """The validated (N, 3, 4) float32 transforms of instances of `shape` (`add_instances`)."""
    where = f"add_instances {shape.kind.name.lower()}"
    transforms = checks.finite_array("xforms", xforms, where)
    if transforms.ndim != 3 or transforms.shape[1:] not in ((3, 4), (4, 4)):
      raise ValueError(f"{where}: xforms must have shape (N, 3, 4) or (N, 4, 4), got {transforms.shape}")
    if transforms.shape[1] == 4 and (np.abs(transforms[:, 3] - _AFFINE_ROW) > 1e-5).any():
      raise ValueError(f"{where}: xforms must have affine last rows (0, 0, 0, 1)")
    with np.errstate(over="ignore"):
      stored = transforms[:, :3, :].astype(np.float32)
    if not np.isfinite(stored).all():
      raise ValueError(f"{where}: xforms must contain finite float32 values")
    return stored

  def add_light(self, light: lights.Light) -> LightId:
    """Adds a canonical UsdLux light; ValueError for an invalid one (`light_checks.check_light`)."""
    light_checks.check_light(light, ninstance=len(self._instances), where=f"add_light {light.path!r}")
    self._lights.append(light)
    self._light_bodies.append(self._instances.bodies.add(light.body))
    return LightId(len(self._lights) - 1)

  def add_environment(self, env: lights.EnvironmentLight) -> EnvironmentId:
    """Adds a canonical UsdLux environment; ValueError for an invalid one (`check_environment`)."""
    light_checks.check_environment(env, ntexture=len(self._textures), where=f"add_environment {env.path!r}")
    self._envs.append(env)
    return EnvironmentId(len(self._envs) - 1)

  def add_camera(self, name: str, camera: Camera) -> CameraId:
    """Adds a named camera; returns its index.

    Raises:
      ValueError: for a camera value out of range (`checks.camera`).
    """
    checks.camera(camera, f"add_camera {name!r}")
    self._cameras.append((name, camera))
    return CameraId(len(self._cameras) - 1)

  # Build ----------------------------------------------------------------------------------------

  @property
  def nmesh(self) -> int:
    """Number of meshes."""
    return len(self._meshes)

  @property
  def ninstance(self) -> int:
    """Number of instances."""
    return len(self._instances)

  def instance_xforms(self) -> np.ndarray[[int, 3, 4], np.dtype[np.float32]]:
    """The (N, 3, 4) transforms of the instances added so far (float32, as stored)."""
    return self._instances.xforms()

  def instance_paths(self) -> list[str]:
    """Source prim paths of all instances added so far ("" for unnamed)."""
    table = self._instances.table()
    paths = table.paths.tolist()
    return [paths[int(i)] if int(i) >= 0 else "" for i in table.prim]

  def set_light_linking(
    self,
    *,
    light_link: Sequence[int] | None = None,
    shadow_link: Sequence[int] | None = None,
    inst_light_link: Sequence[int] | None = None,
    inst_shadow_link: Sequence[int] | None = None,
  ) -> None:
    """Sets 64-bit lightLink / shadowLink bitmasks on lights and instances (stored in `meta`)."""
    data: dict[str, Json] = {}
    if light_link is not None:
      data["light_link"] = [v & 0xFFFFFFFFFFFFFFFF for v in light_link]
    if shadow_link is not None:
      data["shadow_link"] = [v & 0xFFFFFFFFFFFFFFFF for v in shadow_link]
    if inst_light_link is not None:
      data["inst_light_link"] = [v & 0xFFFFFFFFFFFFFFFF for v in inst_light_link]
    if inst_shadow_link is not None:
      data["inst_shadow_link"] = [v & 0xFFFFFFFFFFFFFFFF for v in inst_shadow_link]
    if data:
      self.meta["light_linking"] = data

  def _scene(self, images: Images, previous: Scene | None) -> Scene:
    """The scene of every table (`images`: the image rows; its texel blob comes later); its meshes
    are `previous`' own when the same ones were added."""
    tex = np.asarray(self._textures, dtype=np.int64).reshape(-1, 4)
    cameras = [c for _, c in self._cameras]
    instances = self._instances.table()
    with self.report.timer("build.displacement"):
      displacement.prepare(
        self._meshes,
        instances,
        self._materials,
        self._textures,
        self._images.sources,
        self.displacement_options,
        self.report,
      )
    digest = self._meshes.digest()
    if previous is not None and previous.meta.get(_MESHES) == digest:
      meshes = previous.meshes
    else:
      with self.report.timer("build.morton_reorder"):
        meshes, reordered = geometry.morton_reorder_table(self._meshes.table())
      if reordered:
        self.report.count("build.meshes_morton_reordered", reordered)
      for column in meshes.arrays().values():  # as a loaded scene's
        column.setflags(write=False)
    self.meta[_MESHES] = digest
    return Scene(
      meshes=meshes,
      instances=instances,
      materials=Materials.from_materials(self._materials),
      material_extras=MaterialExtras.from_materials(self._materials),
      textures=Textures.from_columns({"image": tex[:, 0], "colorspace": tex[:, 1], "wrap": tex[:, 2:4]}),
      images=images,
      lights=Lights.from_records(self._lights, bodies=self._light_bodies),
      environments=Environments.from_records(self._envs),
      cameras=Cameras.from_columns(record_columns(cameras, Cameras.SCHEMA), {"names": [n for n, _ in self._cameras]}),
      report=self.report,
      meta=self.meta,
    )

  def _undecided_opacity(self) -> dict[ImageId, list[tuple[int, TextureRef, float]]]:
    """The (material, opacity texture, opacity factor) of every `AlphaMode.AUTO` material, by the
    image whose texels decide it."""
    found: dict[ImageId, list[tuple[int, TextureRef, float]]] = {}
    for i, mat in enumerate(self._materials):
      if mat.ext.alpha_mode == AlphaMode.AUTO:
        ref = mat.texture(Slot.GEOMETRY_OPACITY)
        assert ref is not None  # checks.material
        found.setdefault(self._textures[ref.texture][0], []).append((i, ref, mat.geometry_opacity))
    return found

  def _foldable(self) -> list[bool]:
    """Whether each image may be stored as one texel when it is constant: not one an environment
    reads or a black border surrounds (`Wrap.BLACK`), whose size shows."""
    kept = {image for image, _, ws, wt in self._textures if Wrap.BLACK in (ws, wt)}
    kept |= {self._textures[e.texture][0] for e in self._envs if e.texture >= 0}
    return [i not in kept for i in range(len(self._images))]

  def build(
    self,
    path: str | os.PathLike[str] | None = None,
    *,
    mips: bool = False,
    threads: int | None = None,
    previous: Scene | None = None,
  ) -> Scene:
    """Assembles the scene and decodes its images.

    Args:
      path: write the scene to this `.rayw` file while decoding and return it memory-mapped from
        there.
      mips: store full mip chains (box filter; sRGB filtered in linear space).
      threads: image decode threads, at least 1 (None: the CPU count, at most 32).
      previous: an earlier build of the same source with the same options and code: its images
        whose files did not change are not decoded again, and its meshes are taken when none
        changed.

    Raises:
      ValueError: for `threads` below 1, and for image files that do not decode (all listed), unless
        `missing_files` is "report" (they are grey).
      FileNotFoundError: for files the scene names but that are not there (all listed), unless
        `missing_files` is "report".
    """
    blob.worker_count(threads)  # validated before any work
    if self.report.missing and self.missing_files == "raise":
      files = [f"  {where}: {path}" for path, where in self.report.missing.items()]
      raise FileNotFoundError(_files_message(self.report, files, "cannot be found"))
    infos = self._images.probe(threads)
    with self.report.timer("build.tables"):
      scene = self._scene(self._images.table(infos), previous)
    self.meta["mips"] = mips
    if path is None:
      size = sum(rayw.align(imaging.image_nbytes(info, blob.level_count(info, mips=mips))) for info in infos)
      texels = _TexelBlob(size, None if previous is None else previous.images.data)
      self.meta[_SOURCES] = [*self._decode(scene, infos, texels.extend, mips=mips, threads=threads, previous=previous)]
      scene.images.data = texels.data[: texels.end]
      for column in (scene.images.data, scene.images.digest):  # as a loaded scene's
        column.setflags(write=False)
      return scene
    with rayw.Writer(path) as writer:
      store = functools.partial(writer.extend, "images.data")
      sources: list[Json] = [*self._decode(scene, infos, store, mips=mips, threads=threads, previous=previous)]
      self.meta[_SOURCES] = sources
      scene.write(writer)
    return Scene.load(path)

  def _decode(  # noqa: PLR0913  # the scene, its image layouts, the store, then decode options
    self,
    scene: Scene,
    infos: list[imaging.ImageInfo],
    store: Callable[[Sequence[Texels]], int],
    *,
    mips: bool,
    threads: int | None,
    previous: Scene | None,
  ) -> list[str]:
    """Decodes the images in order, each content stored once by `store` (levels -> byte offset),
    into `scene`'s image rows; decides the alpha mode of `AlphaMode.AUTO` materials.

    Returns the images' source digests (`ImagePool.source_digests`).

    Raises:
      ValueError: for files that do not decode, as `build`.
    """
    images, undecided = scene.images, self._undecided_opacity()
    offsets: dict[bytes, int] = {}  # by content digest
    fold = self._foldable()
    sources = self._images.source_digests(fold)
    with self.report.timer("build.image_decode"):
      known = _images_by_source(previous)
      decoded = self._images.decode(infos, digests=sources, fold=fold, known=known, mips=mips, threads=threads)
      for i, image in enumerate(decoded):
        content = image.digest.tobytes()
        if content not in offsets:
          offsets[content] = store(image.levels)
        images.offset[i], images.digest[i], images.levels[i] = offsets[content], image.digest, len(image.levels)
        images.height[i], images.width[i] = len(image.levels[0]), len(image.levels[0][0])
        for material, ref, factor in undecided.get(ImageId(i), ()):
          # The first component of the slot is the opacity (CHANNEL_RGB: red).
          cutout = is_cutout(image.levels[0], max(ref.channel, 0), ref.scale[0] * factor, ref.bias[0] * factor)
          scene.materials.ext_alpha_mode[material] = AlphaMode.MASK if cutout else AlphaMode.BLEND
    if self.report.unreadable and self.missing_files == "raise":
      files = [f"  {path}: {error}" for path, error in self.report.unreadable.items()]
      raise ValueError(_files_message(self.report, files, "cannot be read"))
    if len(images) > len(offsets):
      self.report.count("images.shared_content", len(images) - len(offsets))
    return sources


def _images_by_source(scene: Scene | None) -> dict[str, blob.Decoded]:
  """The images of a scene built to a file, by source digest."""
  found = None if scene is None else scene.meta.get(_SOURCES)
  if scene is None or not isinstance(found, list):
    return {}
  images = scene.images
  return {
    source: blob.Decoded(levels=[images.level(i, k) for k in range(int(images.levels[i]))], digest=images.digest[i])
    for i, source in enumerate(found)
    if isinstance(source, str) and source
  }


@final
class _TexelBlob:
  """The texel blob of a scene in memory (untouched pages of its upper bound take no memory): the
  blob of the previous build itself while the same images come in the same order."""

  def __init__(self, capacity: int, previous: Column[np.uint8] | None) -> None:
    """A blob of at most `capacity` bytes, zero where nothing is stored."""
    self.capacity = capacity
    self.shared = previous is not None
    self.data = np.zeros(capacity, np.uint8) if previous is None else previous
    self.end = 0

  def extend(self, levels: Sequence[Texels]) -> int:
    """Appends an image's levels (`rayw.Writer.extend`); their byte offset."""
    start = end = self.end
    if self.shared:
      if levels[0].ctypes.data == self.data.ctypes.data + start:  # the previous build's, at its place
        self.end = rayw.align(start + sum(level.nbytes for level in levels))
        return start
      kept, self.data, self.shared = self.data[:start], np.zeros(self.capacity, np.uint8), False
      self.data[:start] = kept
    for level in levels:
      self.data[end : end + level.nbytes] = level.reshape(-1).view(np.uint8)
      end += level.nbytes
    self.end = rayw.align(end)
    return start
