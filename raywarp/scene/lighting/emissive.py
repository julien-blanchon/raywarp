"""Emissive geometry -> rect / disk / sphere / tube lights (a pass over a built `Scene`, its
public tables only).

Emission is otherwise only seen at the hit: an emissive ceiling panel lights nothing. This pass
fits lights to the emitting parts of emissive instances and gives them the parts' emitted
radiance (`Materials.emission`: `emission_color` x `emission_luminance`, nits), so the fixture
lights the room with `lighting.area_lights="ltc"` (with "point": a point light of intensity
L A cos(theta)).

Detection, per instance with an emissive material (radiance >= `min_radiance`; shapes in
`raywarp.scene.lighting.emitter_shapes`):

* boxes whose thinnest side is < `max_thickness` x their largest, and finite planes; other boxes
  one light per face, emitting outwards (faces carrying less than MIN_PART_POWER of the box's
  power, a strip's ends, stay geometry only);
* spheres: a sphere light; capsules, cylinders and ellipsoids: a ball, a tube or disks
  (`emitter_shapes.capsule`, `cylinder`, `ellipsoid`) of their power;
* meshes: the emitting faces (below) as one flat rectangle: the world-space points' oriented
  bounding box (normal = least-variance axis, then the minimum-area rectangle of the projected
  convex hull) must be flat (thickness < `max_thickness` x the largest side) and rectangular (the
  faces' area covering the rectangle, counted on the side that covers most of it, >= `min_fill`
  x its area);
* else one light per connected part of those faces (parts carrying less than MIN_PART_POWER of the
  power stay geometry): a flat rectangle, a flat disk (a round downlight's diffuser), a tube (a
  fluorescent tube in its troffer), a ball (a light bulb), or the rectangle around another flat part
  (a sign's letter). A tube becomes its silhouette (a 2 r x l rect at its surface) facing the side
  its emission leaves the instance's own geometry by, a tube light when it leaves all around. A ball
  becomes the sphere around its globe;
* more than MAX_PARTS parts (an LED array, a louvred ceiling, a chandelier): the parts in
  MAX_PARTS groups of neighbours (`_groups`), one light each with the group's power: the rectangle
  around a flat group, else the group's middle part's shape.

An emitter larger than its faces is dimmed so that it emits their power. An instance, or a part of
one, that fits none of these shapes lights nothing: the load report drops it
(`emissive_light(no shape fits)`).

A one-sided emitter (planes; meshes whose faces agree on a side) gets one light, emitting along the
faces' normals. A two-sided one (boxes, closed or double-sided meshes) gets two, back to back,
one per side, unless one side emits into the instance's own geometry (a diffuser's back facing
its housing: rays from the face hit the mesh), which then gets none. Coplanar rectangles of one
fixture that together fill a rectangle (a diffuser split by frame bars) are one light. Each
light is placed `offset` in front of the emitting face, so shadow rays towards it end before
reaching the geometry: the panel does not shadow its own light. A light that another object hides
is dropped (`_hidden`: an LED strip's back in its channel).
`Lights.instance` records the instance.

Textured emission (meshes with UVs): the texture (the scene's decoded texels, `images/decode.py`,
read at most TEXEL_LIMIT texels wide) is read at each face's centroid UV, and only the faces
emitting at least half the peak (a fixture's diffuser, a screen, a tube) are fitted; a light's
radiance is the factor times the texture's mean over its faces (FACE_SAMPLES stratified points per
face, area-weighted), divided by the light's area over theirs: the light emits the faces' power (a
diffuser's grid lines and dimmer edges included); a tube's silhouette shows the tube's mean surface
radiance. For primitives the factor alone is used (approximate).
"""

from __future__ import annotations

import dataclasses
import hashlib
import json
import warnings
from pathlib import Path
from typing import Final

import numpy as np
import numpy.typing as npt

from raywarp._base.threads import parallel_map
from raywarp.cache.code_version import code_version
from raywarp.cache.paths import cache_dir, write_atomic
from raywarp.scene.images import colorspace, mips
from raywarp.scene.images import decode as imaging
from raywarp.scene.images.colorspace import ColorSpace
from raywarp.scene.images.loops import content
from raywarp.scene.lighting import emitter_fixture as fixtures
from raywarp.scene.lighting import emitter_shapes as shapes
from raywarp.scene.lighting.checks import check_light
from raywarp.scene.lighting.emitter_shapes import Ball, Disk, Emitter, Panel, Tube
from raywarp.scene.model.lights import Light, Lights
from raywarp.scene.model.report import LoadReport
from raywarp.scene.model.scene import Scene
from raywarp.scene.model.tables import MeshView
from raywarp.scene.model.types import (
  CHANNEL_RGB,
  UV_SET_WORLD,
  Array,
  Column,
  InstanceFlags,
  InstanceId,
  InstanceKind,
  LightKind,
  LinearRGBA,
  MaterialId,
  PixelType,
  Rows,
  Slot,
  TextureId,
)

# Emission textures are read at most this many texels wide (box-filtered in linear space).
TEXEL_LIMIT: Final = 256

# A box frame's determinant at or below this is flat: nothing is inside it.
_MIN_BOX_DET: Final = 1e-18

type Vec3 = np.ndarray[[3], np.dtype[np.float64]]
# A fixture's emitting faces become at most this many lights (one per connected part, or per group
# of parts); a part carrying less than MIN_PART_POWER of the fixture's emitted power stays glowing
# geometry only, unless the parts are that many that together they matter (MIN_KEPT_POWER).
MAX_PARTS: Final = 8
MIN_PART_POWER: Final = 0.02
MIN_KEPT_POWER: Final = 0.9
# A flat emitter at most this much larger than the faces it stands for shows their radiance itself.
OWN_AREA: Final = 1.2


def _face_samples(g: int = 8) -> Rows[np.float64, 3]:
  """Stratified barycentric points per face: a g x g grid on the unit square, folded onto the
  triangle."""
  u, v = (a.ravel() for a in np.meshgrid((np.arange(g) + 0.5) / g, (np.arange(g) + 0.5) / g))
  fold = u + v > 1.0
  u, v = np.where(fold, 1.0 - u, u), np.where(fold, 1.0 - v, v)
  # Pulled 1 % towards the centroid: points on an edge would read the neighbouring texel.
  return (0.99 * np.stack([1.0 - u - v, u, v], 1) + 0.01 / 3.0).astype(np.float64)


FACE_SAMPLES: Final = _face_samples()


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class _Emission:
  """The emissive texture binding of a material (`Materials` columns of `Slot.EMISSION_COLOR`)."""

  texels: np.ndarray[[int, int, 4], np.dtype[np.float32]]
  channel: int
  scale: np.ndarray[[3], np.dtype[np.float32]]
  bias: np.ndarray[[3], np.dtype[np.float32]]
  uv_xform: np.ndarray[[2, 3], np.dtype[np.float64]]
  uv_set: int

  def at(self, uvs: Rows[np.float64, 2]) -> Rows[np.float32, 3]:
    """Emitted factor (texel x scale + bias, nearest texel) at mesh UVs `uvs`."""
    m = self.uv_xform
    st = uvs @ m[:, :2].T + m[:, 2]
    h, w = self.texels.shape[:2]
    col = np.mod(np.floor(st[:, 0] * w), w).astype(np.int64)
    row = np.mod(np.floor((1.0 - st[:, 1]) * h), h).astype(np.int64)
    texel = self.texels[row, col]
    c = self.channel
    vals = texel[:, :3] if c == CHANNEL_RGB else np.repeat(texel[:, c : c + 1], 3, 1)
    return vals * self.scale + self.bias


def _texels(scene: Scene, texture: TextureId, cache: dict[TextureId, LinearRGBA]) -> LinearRGBA:
  """Linear RGBA texels of a scene texture, at most TEXEL_LIMIT wide (`_reduced`; read once per
  preparation through `cache`), its color space reported per material binding."""
  space = colorspace.from_code(int(scene.textures.colorspace[texture]))
  pixel = int(scene.images.pixel[int(scene.textures.image[texture])])
  # Reported per material binding, even when another binding reuses these texels.
  if not colorspace.stored_as_is(space, float_texels=pixel != PixelType.U8):
    scene.report.approx(f"emissive_light.texture.colorspace:{space.value}(converted to Rec.709)", f"texture {texture}")
  if texture not in cache:
    cache[texture] = _reduced(scene, texture)
  return cache[texture]


def _reduced(scene: Scene, texture: TextureId) -> LinearRGBA:
  """Linear RGBA texels of a scene texture, at most TEXEL_LIMIT wide (the nearest mip,
  box-filtered)."""
  images = scene.images
  image = int(scene.textures.image[texture])
  space = colorspace.from_code(int(scene.textures.colorspace[texture]))
  size = max(int(images.width[image]), int(images.height[image]))
  level = 0
  while level + 1 < int(images.levels[image]) and (size >> level) > TEXEL_LIMIT:
    level += 1
  pixels = images.level(image, level)
  if colorspace.stored_as_is(space, float_texels=pixels.dtype != np.uint8):
    texels = imaging.linear_rgba(pixels, transfer="srgb" if space == ColorSpace.SRGB_REC709 else "linear")
  else:
    texels = colorspace.decode(pixels, space)
  factor = 1
  while max(texels.shape[:2]) > TEXEL_LIMIT * factor:
    factor *= 2
  return mips.box_reduce(texels, factor)


def _prefetch(scene: Scene, materials: list[MaterialId], cache: dict[TextureId, LinearRGBA]) -> None:
  """Reduces the emission textures of `materials` on the worker threads into `cache` (numpy releases
  the GIL in the decode and the box filter); `_texels` then finds them."""
  slot = Slot.EMISSION_COLOR
  textures = sorted({TextureId(int(scene.materials.tex[m, slot])) for m in materials} - {TextureId(-1)})
  if len(textures) < 2:
    return
  cache.update(zip(textures, parallel_map(lambda t: _reduced(scene, t), textures), strict=True))


def _emission(
  scene: Scene, material: MaterialId, cache: dict[MaterialId, _Emission | None], texels: dict[TextureId, LinearRGBA]
) -> _Emission | None:
  """The emissive texture binding of `material` (None: untextured), its texels read once."""
  if material in cache:
    return cache[material]
  mats = scene.materials
  texture = TextureId(int(mats.tex[material, Slot.EMISSION_COLOR]))
  out = None
  if texture >= 0:
    out = _Emission(
      texels=_texels(scene, texture, texels),
      channel=int(mats.tex_channel[material, Slot.EMISSION_COLOR]),
      scale=mats.tex_scale[material, Slot.EMISSION_COLOR, :3],
      bias=mats.tex_bias[material, Slot.EMISSION_COLOR, :3],
      uv_xform=mats.uv_xform[material, Slot.EMISSION_COLOR].astype(np.float64),
      uv_set=int(mats.uv_set[material, Slot.EMISSION_COLOR]),
    )
  cache[material] = out
  return out


def _box_panel(xform: np.ndarray[[3, 4], np.dtype[np.float64]], size: Vec3, max_thickness: float) -> Panel | None:
  """The panel of a box thinner than `max_thickness` x its largest side (two-sided; a zero
  thickness included), or None."""
  axes = xform[:, :3] * size[None, :]  # world half-extent vectors
  lengths = np.linalg.norm(axes, axis=0)
  k = int(np.argmin(lengths))
  others = [j for j in range(3) if j != k]
  # Half extents on both sides: thickness / largest side = lengths[k] / max(lengths).
  if lengths.min() >= max_thickness * lengths.max() or lengths[others].min() <= 0:
    return None
  if lengths[k] > 0.0:
    normal = axes[:, k] / lengths[k]
  else:
    # A zero-thickness box (size or scale 0 across it): the normal of its two sides' plane.
    normal = np.cross(axes[:, others[0]], axes[:, others[1]])
    if not shapes.norm3(normal) > 0.0:
      return None
    normal = normal / shapes.norm3(normal)
  return Panel(
    centre=xform[:, 3],
    normal=normal,
    axis=axes[:, others[0]] / lengths[others[0]],
    half=lengths[others],
    half_thickness=float(lengths[k]),
    side=0,
  )


def _box_faces(xform: np.ndarray[[3, 4], np.dtype[np.float64]], size: Vec3) -> list[Panel]:
  """The faces of a solid box (not a panel) as one-sided panels emitting outwards, but those
  carrying less than MIN_PART_POWER of the box's emitted power (a strip's ends): an emissive box
  then lights its surroundings as the area lights it is (the GI probes and the camera rays sample
  it directly, not by chance hits)."""
  axes = xform[:, :3] * size[None, :]  # world half-extent vectors
  lengths = np.linalg.norm(axes, axis=0)
  if lengths.min() <= 0.0:
    return []
  areas = [4.0 * float(np.prod(np.delete(lengths, k))) for k in range(3)]
  total = 2.0 * sum(areas)
  faces = []
  for k in range(3):
    if areas[k] < MIN_PART_POWER * total:
      continue
    others = [j for j in range(3) if j != k]
    for sign in (1.0, -1.0):
      normal = sign * axes[:, k] / lengths[k]
      faces.append(
        Panel(
          centre=xform[:, 3] + sign * axes[:, k],
          normal=normal,
          axis=axes[:, others[0]] / lengths[others[0]],
          half=lengths[others],
          half_thickness=0.0,
          side=1,
        )
      )
  return faces


def _hidden(scene: Scene, lights: Lights, offset: float) -> np.ndarray[[int], np.dtype[np.bool_]]:
  """(n,) the panel lights that light nothing: inside another box instance (an emissive box's face
  against a wall or the floor), or placed through the surface of an opaque mesh that covers their
  face (an LED strip's back in its channel)."""
  hidden = np.zeros(len(lights), np.bool_)
  if len(lights):
    hidden |= _in_a_box(scene, lights)
    hidden |= _behind_a_mesh(scene, lights, offset)
  return hidden


def _in_a_box(scene: Scene, lights: Lights) -> np.ndarray[[int], np.dtype[np.bool_]]:
  """(n,) whether each light's centre is inside a box instance other than its own."""
  inst = scene.instances
  boxes = np.flatnonzero((np.asarray(inst.kind) == int(InstanceKind.BOX)) & np.all(inst.size > 0.0, axis=1))
  frames = inst.xform[boxes, :, :3].astype(np.float64) * inst.size[boxes, None, :].astype(np.float64)
  solid = np.abs(np.linalg.det(np.where(np.isfinite(frames), frames, 0.0))) > _MIN_BOX_DET
  boxes, inverse = boxes[solid], np.linalg.inv(frames[solid])
  centres = inst.xform[boxes, :, 3].astype(np.float64)
  out = np.zeros(len(lights), np.bool_)
  for k, (centre, own) in enumerate(zip(lights.xform[:, :, 3], lights.instance, strict=True)):
    local = np.einsum("bij,bj->bi", inverse, centre - centres)
    out[k] = bool(np.any(np.all(np.abs(local) < 1.0, axis=1) & (boxes != own)))
  return out


def _behind_a_mesh(scene: Scene, lights: Lights, offset: float) -> np.ndarray[[int], np.dtype[np.bool_]]:
  """(n,) whether opaque meshes of the light's body cover all its face: the way from the face to
  the light (`offset` in front of it) enters their surface at every point of the face's grid."""
  inst, mats, meshes = scene.instances, scene.materials, scene.meshes
  opaque = (mats.transmission_weight == 0.0) & (mats.geometry_opacity == 1.0) & (mats.tex[:, Slot.GEOMETRY_OPACITY] < 0)
  covers = (np.asarray(inst.kind) == int(InstanceKind.MESH)) & (np.asarray(inst.mesh) >= 0)
  covers &= (np.asarray(inst.flags) & int(InstanceFlags.CAST_SHADOW)) != 0
  covers &= np.append(opaque, True)[inst.material]  # material -1: the default one, opaque
  covers = np.flatnonzero(covers)
  boxes = meshes.aabb[inst.mesh[covers]].astype(np.float64)
  xforms = inst.xform[covers].astype(np.float64)
  middle = np.einsum("cij,cj->ci", xforms[:, :, :3], boxes.mean(1)) + xforms[:, :, 3]
  half = np.einsum("cij,cj->ci", np.abs(xforms[:, :, :3]), 0.5 * (boxes[:, 1] - boxes[:, 0]))
  across, wide = middle[:, 0].copy(), half[:, 0].copy()
  # The way starts just inside the face: a surface in the face's own plane covers it.
  way = 1.05 * offset
  out = np.zeros(len(lights), np.bool_)
  for k in np.flatnonzero(np.isin(lights.kind, (LightKind.RECT, LightKind.DISK))).tolist():
    xform = lights.xform[k].astype(np.float64)
    emit = -xform[:, 2]
    disk = lights.kind[k] == LightKind.DISK
    size = np.full(2, lights.radius[k]) if disk else 0.5 * np.array([lights.width[k], lights.height[k]])
    face = xform[:, 3] - emit * way + (fixtures.face_grid(disk=bool(disk)) * size) @ xform[:, :2].T
    centre, extent = face.mean(0), np.abs(face - face.mean(0)).max(0)
    rows = np.flatnonzero(np.abs(across - centre[0]) <= wide + extent[0] + way)  # a scene's few on one axis first
    rows = rows[np.all(np.abs(middle[rows] - centre) <= half[rows] + extent + way, axis=1)]
    rows = rows[(covers[rows] != lights.instance[k]) & (inst.body[covers[rows]] == lights.body[k])]
    covered = np.zeros(len(face), np.bool_)
    for c in _crossed(face, emit * way, xforms, boxes, rows.astype(np.int64, copy=False)).tolist():
      inverse, mesh = np.linalg.inv(xforms[c, :, :3]), meshes.get(int(inst.mesh[covers[c]]))
      local = (face - xforms[c, :, 3]) @ inverse.T
      covered |= fixtures.enters(mesh.points, mesh.tris, local, step=inverse @ emit * way)
      if covered.all():
        break
    out[k] = bool(covered.all())
  return out


def _crossed(
  origins: Rows[np.float64, 3],
  step: Vec3,
  xforms: np.ndarray[[int, 3, 4], np.dtype[np.float64]],
  boxes: np.ndarray[[int, 2, 3], np.dtype[np.float64]],
  rows: Column[np.int64],
) -> Column[np.int64]:
  """The `rows` of invertible `xforms` whose mesh bounds (`boxes`, in the mesh's own frame) meet the
  bounds of the segments origin -> origin + `step`: the others have no triangle near one."""
  rows = rows[np.linalg.det(xforms[rows, :, :3]) != 0.0]
  inverse = np.linalg.inv(xforms[rows, :, :3])
  ends = np.concatenate([origins, origins + step])
  local = np.einsum("cij,cpj->cpi", inverse, ends[None] - xforms[rows, None, :, 3])
  margin = 1e-6 * (np.abs(local).max(1) + np.abs(boxes[rows]).max(1))  # rounding of the local points
  meets = (boxes[rows, 1] >= local.min(1) - margin) & (boxes[rows, 0] <= local.max(1) + margin)
  return rows[meets.all(1)]


def _plane_panel(xform: np.ndarray[[3, 4], np.dtype[np.float64]], size: Vec3) -> Panel | None:
  """The panel of a finite plane (one-sided, along its +Z), or None (no area: a zero size, or a
  transform that flattens it to a line or a point)."""
  if size[0] <= 0 or size[1] <= 0:
    return None
  lin = xform[:, :3]
  sx, sy = shapes.norm3(lin[:, 0]), shapes.norm3(lin[:, 1])
  normal = np.cross(lin[:, 0], lin[:, 1])
  if not shapes.norm3(normal) > 0.0:
    return None
  normal = normal / shapes.norm3(normal)
  return Panel(
    centre=xform[:, 3],
    normal=normal,
    axis=lin[:, 0] / sx,
    half=np.array([size[0] * sx, size[1] * sy]),
    half_thickness=0.0,
    side=1,
  )


def _subset(points: Rows[np.float64, 3], tris: Rows[np.int64, 3]) -> tuple[Rows[np.float64, 3], Rows[np.int64, 3]]:
  """(the points `tris` use, `tris` re-indexed into them)."""
  used = np.unique(tris)
  remap = np.zeros(len(points), np.int64)
  remap[used] = np.arange(len(used))
  return points[used], remap[tris]


def _emitting_area(e: Emitter) -> float:
  """The area a flat emitter's faces' power spreads over: one side's area per side the faces
  cover (a two-sided fit, `side` 0, emits from both: a closed thin box or a double-layer sheet,
  whose faces' power counts both layers), fixed before `open_sides` drops a side into the
  fixture."""
  return shapes.area(e) * (2.0 if isinstance(e, Panel | Disk) and e.side == 0 else 1.0)


def _part(
  points: Rows[np.float64, 3],
  tris: Rows[np.int64, 3],
  fixture: tuple[Rows[np.float64, 3], Rows[np.int64, 3]],
  *,
  limits: tuple[float, float],
  offset: float,
) -> tuple[Emitter, float] | None:
  """(emitter, area its power spreads over) of one connected emitting part, or None.

  An emitter emits the part's power over its own area, per emitting side (`_emitting_area`), but a
  tube's silhouette (facing the side its emission leaves the `fixture` (points, triangles) by):
  the tube's surface radiance, the part's power over its faces' area.
  """
  max_thickness, min_fill = limits
  flat = shapes.flat(points, tris, max_thickness)  # the rectangle and the disk test the same fit
  panel = shapes.mesh_panel(flat, min_fill=min_fill)
  if panel is not None:
    return panel, _emitting_area(panel)
  disk = shapes.mesh_disk(flat, min_fill=min_fill)
  if disk is not None:
    return disk, _emitting_area(disk)
  tube = shapes.mesh_tube(points, tris, limits[1])
  if tube is None:
    ball = shapes.mesh_ball(points, tris, offset=offset)
    rest = ball if ball is not None or flat is None else flat.panel
    return None if rest is None else (rest, _emitting_area(rest))
  side = fixtures.open_side(tube, fixture[0], fixture[1], offset=offset)
  if side is None:
    bare = dataclasses.replace(tube, radius=tube.radius + offset)
    return bare, _emitting_area(bare)
  faces = float(shapes.face_areas(points, tris).sum())
  silhouette = Panel(
    centre=tube.centre + side * tube.radius,
    normal=side,
    axis=tube.axis,
    half=np.array([0.5 * tube.length, tube.radius]),
    half_thickness=0.0,
    side=1,
  )
  return silhouette, faces


def _groups(centres: Rows[np.float64, 3], count: int) -> list[Column[np.int64]]:
  """The parts at `centres` in at most `count` groups of neighbours: the widest group is halved at
  the middle of its longest side until there are `count` (or no two parts are apart)."""
  groups = [np.arange(len(centres)).astype(np.int64)]
  while len(groups) < count:
    extents = [np.ptp(centres[g], axis=0) for g in groups]
    k = max(range(len(groups)), key=lambda g: float(extents[g].max()))
    axis = max(range(3), key=lambda a: float(extents[k][a]))
    if extents[k][axis] <= 0.0:
      break
    group = groups.pop(k)
    along = centres[group, axis]
    low = along < 0.5 * (along.min() + along.max())
    groups += [group[low], group[~low]]
  return groups


def _fit_groups(
  points: Rows[np.float64, 3],
  tris: Rows[np.int64, 3],
  power: Rows[np.float64, 3],
  *,
  parts: list[Column[np.int64]],
  fixture: tuple[Rows[np.float64, 3], Rows[np.int64, 3]],
  limits: tuple[float, float],
  offset: float,
) -> tuple[list[tuple[Emitter, Vec3]], int]:
  """((emitter, radiance scale) list, parts without a light) of a fixture of more than MAX_PARTS
  `parts`: one emitter with the power of each group of neighbours (`_groups`)."""
  corners = points[tris].mean(1)
  centres = np.stack([corners[faces].mean(0) for faces in parts])
  out: list[tuple[Emitter, Vec3]] = []
  dark = 0
  for group in _groups(centres, MAX_PARTS):
    faces = np.concatenate([parts[int(k)] for k in group])
    total = power[faces].sum(0)
    flat = shapes.flat(*_subset(points, tris[faces]), limits[0])
    if flat is not None:
      emitter: Emitter = fixtures.open_sides(flat.panel, *fixture, offset=offset)
      out.append((emitter, total / _emitting_area(flat.panel)))
      continue
    middle = group[int(np.argmin(np.linalg.norm(centres[group] - centres[group].mean(0), axis=1)))]
    found = _part(*_subset(points, tris[parts[int(middle)]]), fixture, limits=limits, offset=offset)
    if found is None:
      dark += len(group)
    else:
      out.append((fixtures.open_sides(found[0], *fixture, offset=offset), total / found[1]))
  return out, dark


def _fit(
  points: Rows[np.float64, 3],
  tris: Rows[np.int64, 3],
  power: Rows[np.float64, 3],
  *,
  uniform: bool,
  fixture: tuple[Rows[np.float64, 3], Rows[np.int64, 3]],
  limits: tuple[float, float],
  offset: float,
) -> tuple[list[tuple[Emitter, Vec3]], int]:
  """((emitter, radiance scale) list, parts without a light) of emitting faces `tris` with power
  `power` (per face: factor x area): one flat rectangle over all of them, else one emitter per
  connected part (`_part`), or per group of parts beyond MAX_PARTS of them (`_fit_groups`); a part
  carrying less than MIN_PART_POWER of the power stays geometry.
  A two-sided emitter loses the side that emits into its `fixture` (`emitter_fixture.open_sides`),
  and coplanar part rectangles filling a common one become it (`emitter_fixture.merge_coplanar`).
  `uniform`: an untextured emission (scale 1: an emitter as large as the faces shows their
  radiance).
  """
  sub_points, sub_tris = _subset(points, tris)
  whole = shapes.mesh_panel(shapes.flat(sub_points, sub_tris, limits[0]), min_fill=limits[1])
  if whole is not None:
    scale = np.ones(3) if uniform else power.sum(0) / _emitting_area(whole)
    return [(fixtures.open_sides(whole, *fixture, offset=offset), scale)], 0
  parts = shapes.components(sub_points, sub_tris)
  total = float(power.sum(0).max())
  powers = np.array([float(power[faces].sum(0).max()) for faces in parts])
  strong = [parts[int(k)] for k in np.flatnonzero(powers >= MIN_PART_POWER * total)]
  if len(strong) > MAX_PARTS or powers[powers >= MIN_PART_POWER * total].sum() < MIN_KEPT_POWER * total:
    return _fit_groups(sub_points, sub_tris, power, parts=parts, fixture=fixture, limits=limits, offset=offset)
  out: list[tuple[Emitter, Vec3]] = []
  dark = 0
  for faces in strong:
    p = power[faces].sum(0)
    part_points, part_tris = _subset(sub_points, sub_tris[faces])
    found = _part(part_points, part_tris, fixture, limits=limits, offset=offset)
    if found is not None:
      emitter = fixtures.open_sides(found[0], *fixture, offset=offset)
      # A flat light on the faces shows their radiance; one around them, or over gaps, their power.
      own = uniform and isinstance(emitter, Panel | Disk)
      own = own and found[1] <= OWN_AREA * float(shapes.face_areas(part_points, part_tris).sum())
      out.append((emitter, np.ones(3) if own else p / max(found[1], 1e-30)))
    else:
      box_faces = shapes.mesh_box(part_points, part_tris, min_fill=limits[1], min_part_power=MIN_PART_POWER)
      if box_faces:
        box_area = max(float(shapes.face_areas(part_points, part_tris).sum()), 1e-30)
        scale = np.ones(3) if uniform else p / box_area
        out.extend((face, scale) for face in box_faces)
      else:
        dark += 1
  return fixtures.merge_coplanar(out), dark


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class _Fit:
  """The lights to be of an instance.

  Attributes:
    emitters: (emitter, radiance scale) of each.
    dark: emitting parts that fit no shape: they light nothing.
    textured: the scales hold the emission texture.
  """

  emitters: list[tuple[Emitter, Vec3]] = dataclasses.field(default_factory=list)
  dark: int = 0
  textured: bool = False


def _mesh_emitters(
  mesh: MeshView,
  xform: np.ndarray[[3, 4], np.dtype[np.float64]],
  *,
  emission: _Emission | None,
  limits: tuple[float, float],
  offset: float,
) -> _Fit:
  """The emitters of a mesh placed by `xform` (the frame the
  emitters are fitted in; `offset` in that frame's units).

  Textured (meshes with UVs): the faces (with UVs) emitting at least half the peak at their
  centroid, their power the texture's mean over each face (FACE_SAMPLES) times its area;
  without UVs, or for a world-projected texture (UV_SET_WORLD), the texture is ignored (factor
  only, reported by `_panel_lights`): every face, uniform.
  """
  world = mesh.points.astype(np.float64) @ xform[:, :3].T + xform[:, 3]
  tris = mesh.tris.astype(np.int64)
  if float(np.linalg.det(xform[:, :3])) < 0.0:
    tris = tris[:, [0, 2, 1]]
  uv1 = emission is not None and emission.uv_set == 1
  uvs, uv_idx = (mesh.uvs1, mesh.uv1_idx) if uv1 else (mesh.uvs, mesh.uv_idx)
  if len(tris) == 0:
    return _Fit()
  if emission is None or len(uvs) == 0 or emission.uv_set == UV_SET_WORLD:
    area = shapes.face_areas(world, tris)
    emitters, dark = _fit(
      world, tris, np.repeat(area[:, None], 3, 1), uniform=True, fixture=(world, tris), limits=limits, offset=offset
    )
    return _Fit(emitters=emitters, dark=dark)
  tri_uv = uvs[np.maximum(uv_idx, 0)].astype(np.float64)  # corner UVs (faces without: masked)
  e = emission.at(tri_uv.mean(1))
  lum = np.where(np.all(uv_idx >= 0, axis=1), e.max(1), 0.0)
  if lum.max() <= 0:
    return _Fit(textured=True)
  lit = lum >= 0.5 * lum.max()
  sub = tris[lit]
  area = shapes.face_areas(world, sub)
  points = np.einsum("sk,fkd->fsd", FACE_SAMPLES, tri_uv[lit]).reshape(-1, 2)
  face_mean = emission.at(points).reshape(int(lit.sum()), len(FACE_SAMPLES), 3).mean(1)
  power: Rows[np.float64, 3] = (face_mean * area[:, None]).astype(np.float64)
  emitters, dark = _fit(world, sub, power, uniform=False, fixture=(world, tris), limits=limits, offset=offset)
  return _Fit(emitters=emitters, dark=dark, textured=True)


def _lights(e: Emitter, radiance: Vec3, offset: float, *, instance: InstanceId, name: str) -> list[Light]:
  """The rect (panel) or disk light(s) of an emitter: one per emitting side, `offset` in front of
  its face; the sphere light of a ball, the tube light of a tube. The color is the emitter's
  radiance [nits] (intensity 1, exposure 0: the upload's radiance is exactly that color)."""
  r, g, b = (float(c) for c in radiance)
  if isinstance(e, Ball):
    xform = np.c_[np.eye(3), e.centre]
    path = f"{name}#emissive_light"
    return [Light(kind=LightKind.SPHERE, color=(r, g, b), radius=e.radius, xform=xform, instance=instance, path=path)]
  if isinstance(e, Tube):
    xform = np.c_[e.axis, *shapes.frame(e.axis), e.centre]
    path = f"{name}#emissive_light"
    kind = LightKind.CYLINDER
    return [Light(kind=kind, color=(r, g, b), radius=e.radius, length=e.length, xform=xform, instance=instance, path=path)]
  out: list[Light] = []
  if isinstance(e, Panel):
    kind, axis, width, height, radius = LightKind.RECT, e.axis, float(2.0 * e.half[0]), float(2.0 * e.half[1]), 0.0
  else:
    kind, axis, width, height, radius = LightKind.DISK, shapes.frame(e.normal)[0], 0.0, 0.0, float(e.radius)
  for side in (1, -1) if e.side == 0 else (e.side,):
    emit = e.normal * side
    z = -emit  # a rect / disk light emits along its -Z
    x = axis - z * float(axis @ z)
    x = x / shapes.norm3(x)
    xform = np.zeros((3, 4))
    xform[:, 0], xform[:, 1], xform[:, 2] = x, np.cross(z, x), z
    xform[:, 3] = e.centre + emit * (e.half_thickness + offset)
    suffix = "#emissive_light" if side == 1 or e.side != 0 else "#emissive_light_back"
    out.append(
      Light(
        kind=kind,
        color=(r, g, b),
        radius=radius,
        width=width,
        height=height,
        length=0.0,
        angle=0.0,
        xform=xform,
        instance=instance,
        path=name + suffix,
      )
    )
  return out


@dataclasses.dataclass(slots=True, frozen=True, kw_only=True)
class _Fits:
  """What one preparation reuses: emission bindings, reduced texels and the mesh fits per (mesh,
  material, scale) in the mesh's own frame (`_instance_emitters`)."""

  emissions: dict[MaterialId, _Emission | None] = dataclasses.field(default_factory=dict)
  texels: dict[TextureId, LinearRGBA] = dataclasses.field(default_factory=dict)
  local: dict[tuple[int, int, float], _Fit] = dataclasses.field(default_factory=dict)


def _round_emitters(kind: InstanceKind, xform: np.ndarray[[3, 4], np.dtype[np.float64]], size: Vec3, *, offset: float) -> _Fit:
  """The emitters of a sphere, capsule, cylinder or ellipsoid, `offset` outside its surface, with
  its power (none under a transform that shears or stretches it)."""
  scale = shapes.similarity(xform)
  if scale is None or size[0] <= 0.0:
    return _Fit(dark=1)
  centre, axes = xform[:, 3], xform[:, :3] / scale
  size = size * scale
  radius, half = float(size[0]), float(size[1])
  if kind == InstanceKind.CYLINDER:
    emitters = shapes.cylinder(centre, axes[:, 2], radius, half)
    total = shapes.primitive_area(kind, size)
    emitters = [e for e in emitters if shapes.area(e) >= MIN_PART_POWER * total]
    return _Fit(emitters=[(_grown(e, offset), np.full(3, shapes.area(e) / shapes.area(_grown(e, offset)))) for e in emitters])
  if kind == InstanceKind.SPHERE:
    area, found = 4.0 * np.pi * radius**2, [Ball(centre=centre, radius=radius)]
  elif kind == InstanceKind.CAPSULE:
    area, found = shapes.primitive_area(kind, size), shapes.capsule(centre, axes[:, 2], radius, half)
  else:
    area, found = shapes.primitive_area(kind, size), shapes.ellipsoid(centre, axes, size)
  grown = [_grown(e, offset) for e in found]
  return _Fit(emitters=[(e, np.full(3, area / _emitting_area(e))) for e in grown])


def _grown(e: Emitter, offset: float) -> Emitter:
  """A ball or a tube `offset` outside its surface, where its light is placed (`_lights` moves the
  flat ones)."""
  return dataclasses.replace(e, radius=e.radius + offset) if isinstance(e, Ball | Tube) else e


def _instance_emitters(scene: Scene, i: int, fits: _Fits, *, limits: tuple[float, float], offset: float) -> _Fit:
  """The emitters of instance `i`.

  A mesh under a similarity (uniform scale x rotation + translation) is fitted once per (mesh,
  material, scale) in its own frame and the emitters placed (`emitter_shapes.placed`: the fits
  are equivariant, the radiance scales invariant); under another transform, in world space.
  """
  inst = scene.instances
  kind, xform, size = int(inst.kind[i]), inst.xform[i].astype(np.float64), inst.size[i].astype(np.float64)
  if kind == InstanceKind.MESH and int(inst.mesh[i]) >= 0:
    mesh_id, material = int(inst.mesh[i]), MaterialId(int(inst.material[i]))
    emission = _emission(scene, material, fits.emissions, fits.texels)
    scale = shapes.similarity(xform)
    if scale is None:
      return _mesh_emitters(scene.meshes.get(mesh_id), xform, emission=emission, limits=limits, offset=offset)
    key = (mesh_id, int(material), scale)
    if key not in fits.local:
      own = np.c_[np.eye(3), np.zeros(3)]
      fits.local[key] = _mesh_emitters(scene.meshes.get(mesh_id), own, emission=emission, limits=limits, offset=offset / scale)
    fit = fits.local[key]
    return dataclasses.replace(fit, emitters=[(shapes.placed(e, xform, scale), k) for e, k in fit.emitters])
  if kind == InstanceKind.BOX:
    panel = _box_panel(xform, size, limits[0])
    faces = _box_faces(xform, size) if panel is None else [panel]
  elif kind == InstanceKind.PLANE:
    panel = _plane_panel(xform, size)
    faces = [] if panel is None else [panel]
  else:
    return _round_emitters(InstanceKind(kind), xform, size, offset=offset)
  return _Fit(emitters=[(face, np.ones(3)) for face in faces], dark=int(not faces))


@dataclasses.dataclass(frozen=True, slots=True, kw_only=True)
class _Limits:
  """The detection thresholds of `add_panel_lights`."""

  min_radiance: float
  max_thickness: float
  min_fill: float
  offset: float


def add_panel_lights(
  scene: Scene,
  *,
  min_radiance: float = 1.0,
  max_thickness: float = 0.02,
  min_fill: float = 0.9,
  offset: float = 2.0e-3,
) -> Scene:
  """`scene` plus rect / disk / sphere / tube lights for the flat parts, tubes and balls of
  every emissive instance.

  The fit is remembered on disk (`<cache dir>/emissive/panels-<key>.npz`: the added lights and
  the report entries) under the digest of everything it reads (`_fit_key`): the emissive
  instances, their materials' emission and emission textures (image content digests), their
  meshes, the thresholds and the code; a repeat upload of the same scene fits nothing. The lights
  that other instances hide (`_hidden`) are dropped on every upload.
  """
  limits = _Limits(min_radiance=min_radiance, max_thickness=max_thickness, min_fill=min_fill, offset=offset)
  lit = _lit_instances(scene, min_radiance)
  root = cache_dir()
  path = None if root is None or not len(lit) else root / "emissive" / f"panels-{_fit_key(scene, lit, limits)}.npz"
  cached = None if path is None else _read_fit(path)
  if cached is None:
    report = LoadReport(source=scene.report.source)
    added = _panel_lights(dataclasses.replace(scene, report=report), lit, limits)
    if path is not None:
      _write_fit(path, added, report)
  else:
    added, report = cached
  added = added.take(np.flatnonzero(~_hidden(scene, added, offset)))
  scene.report.merge(report)
  scene.report.count("lights.emissive_panels", len(added))
  return dataclasses.replace(scene, lights=scene.lights.concat(added))


def _lit_instances(scene: Scene, min_radiance: float) -> Column[np.int64]:
  """The instances with an emissive material (radiance >= `min_radiance`)."""
  mats = scene.materials
  emitted = mats.emission()
  bright = np.flatnonzero(emitted.max(axis=1) >= min_radiance) if len(mats) else np.zeros(0, np.int64)
  return np.flatnonzero(np.isin(np.asarray(scene.instances.material), bright)).astype(np.int64, copy=False)


def _fit_key(scene: Scene, lit: Column[np.int64], limits: _Limits) -> str:
  """The digest of every input of `_panel_lights` (`add_panel_lights`). Images are identified by
  their content digests (`Images.digest`, set by `SceneBuilder`; an edit of an image's texels must
  set its digest anew).

  Raises:
    ValueError: for an emission image without a content digest.
  """
  inst, mats, textures = scene.instances, scene.materials, scene.textures
  h = hashlib.blake2b(digest_size=20)

  def add(*arrays: npt.ArrayLike) -> None:
    """Hashes each array's dtype, shape and bytes."""
    for value in arrays:
      a: Array = np.ascontiguousarray(value)
      h.update(f"{a.dtype.str}{a.shape}".encode())
      h.update(content(a))

  h.update(repr((code_version("raywarp.scene"), dataclasses.astuple(limits), len(inst), len(textures))).encode())
  add(lit, inst.kind[lit], inst.xform[lit], inst.size[lit], inst.mesh[lit], inst.material[lit], inst.prim[lit], inst.body[lit])
  prims = np.asarray(inst.prim)[lit]
  h.update(repr([inst.paths[int(p)] if p >= 0 else "" for p in prims]).encode())
  material = np.unique(np.asarray(inst.material)[lit])
  slot = Slot.EMISSION_COLOR
  add(mats.emission()[material], mats.tex[material, slot], mats.tex_channel[material, slot], mats.tex_scale[material, slot])
  add(mats.tex_bias[material, slot], mats.uv_xform[material, slot], mats.uv_set[material, slot])
  texture = np.asarray(mats.tex[material, slot])
  texture = texture[texture >= 0]
  digests = np.asarray(scene.images.digest)[np.asarray(textures.image)[texture]]
  if len(digests) and not digests.reshape(len(digests), -1).any(axis=1).all():
    raise ValueError("an emission image has no content digest (Images.digest): a scene not made by SceneBuilder")
  add(textures.colorspace[texture], digests)
  hm = scene.meshes
  for mesh in np.unique(np.asarray(inst.mesh)[lit]).tolist():
    if mesh >= 0:
      tris = slice(int(hm.tri_adr[mesh]), int(hm.tri_adr[mesh]) + int(hm.tri_num[mesh]))
      va, ua, u1a = int(hm.vert_adr[mesh]), int(hm.uv_adr[mesh]), int(hm.uv1_adr[mesh])
      add(hm.points[va : va + int(hm.vert_num[mesh])], hm.tris[tris])
      add(hm.uvs[ua : ua + int(hm.uv_num[mesh])], hm.uv_idx[tris])
      add(hm.uvs[u1a : u1a + int(hm.uv1_num[mesh])], hm.uv1_idx[tris])
  return h.hexdigest()


def _read_fit(path: Path) -> tuple[Lights, LoadReport] | None:
  """A remembered fit (`_write_fit`), or None (a miss; a damaged file warns and is fitted again)."""
  try:
    with np.load(path, allow_pickle=False) as data:
      arrays = {k[2:]: data[k] for k in data.files if k.startswith("l.")}
      report = LoadReport.from_dict(json.loads(bytes(data["report"]).decode()))
    return Lights.from_arrays(arrays), report
  except FileNotFoundError:
    return None
  except (OSError, ValueError, KeyError, TypeError) as e:
    warnings.warn(f"raywarp cache: unreadable {path} ({e}); fitting the emissive lights again", RuntimeWarning, stacklevel=3)
    return None


def _write_fit(path: Path, added: Lights, report: LoadReport) -> None:
  """Remembers a fit atomically (`cache.paths.write_atomic`: a failed write warns and leaves no
  entry)."""
  text = np.frombuffer(json.dumps(report.to_dict()).encode(), np.uint8)
  lights = {f"l.{k}": v for k, v in added.arrays().items()}
  write_atomic(path, lambda f: np.savez(f, allow_pickle=False, report=text, **lights), "emissive fit cache")


def _panel_lights(scene: Scene, lit: Column[np.int64], limits: _Limits) -> Lights:
  """The lights `add_panel_lights` adds for the emissive instances `lit` (reported to
  `scene.model.report`)."""
  inst, mats, report = scene.instances, scene.materials, scene.report
  thresholds = (limits.max_thickness, limits.min_fill)
  fits = _Fits()
  emitted = mats.emission()
  material = np.asarray(inst.material)
  # Only meshes read emission textures (`_instance_emitters`; primitives use the factor alone).
  meshes = lit[(np.asarray(inst.kind)[lit] == InstanceKind.MESH) & (np.asarray(inst.mesh)[lit] >= 0)]
  _prefetch(scene, [MaterialId(int(m)) for m in np.unique(material[meshes])], fits.texels)
  added: list[Light] = []
  bodies: list[int] = []
  for i in lit.tolist():
    mid = int(material[i])
    radiance = emitted[mid]
    fit = _instance_emitters(scene, i, fits, limits=thresholds, offset=limits.offset)
    emitters, textured = fit.emitters, fit.textured
    prim = int(inst.prim[i])
    name = inst.paths[prim] if prim >= 0 else f"instance{i}"
    if emitters and int(mats.tex[mid, Slot.EMISSION_COLOR]) >= 0 and not textured:
      report.approx("emissive_light.texture(factor only)", name)
    if fit.dark:
      report.drop("emissive_light(no shape fits)", name, fit.dark)
    for k, (emitter, scale) in enumerate(emitters):
      if textured and (radiance * scale).max() < limits.min_radiance:
        continue
      # One path per light: a fixture's parts are numbered.
      part = name if len(emitters) == 1 else f"{name}#part{k}"
      new = _lights(emitter, radiance * scale, limits.offset, instance=InstanceId(i), name=part)
      for light in new:
        check_light(light, ninstance=len(inst), where=f"emissive light {light.path!r}")
      added += new
      bodies += [int(inst.body[i])] * len(new)
  return Lights.from_records(added, bodies=bodies)
