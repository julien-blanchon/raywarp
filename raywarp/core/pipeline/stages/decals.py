"""`Decals`: the projected decals of a renderer (`Renderer.set_decals`): their table and the pass
that composites them onto the linear HDR image before the display (`core/post/decals.py`)."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, cast, final

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.structs import WANT_RGB
from raywarp.core.outputs.render_outputs import camera_view
from raywarp.core.pipeline.cameras import conformed
from raywarp.core.post.decals import Decal, DecalPass

if TYPE_CHECKING:
  from raywarp._base.dims import AnyDeviceArray
  from raywarp.core.outputs.render_outputs import Buffers
  from raywarp.core.pipeline.cameras import CameraRig
  from raywarp.core.pipeline.frame import Frame
  from raywarp.settings import RenderSettings

type DecalTable = wp.array[Decal, [int, int]]
# What `Renderer.set_decals` takes: (k,) decals of every world, (1 or nworld, k) per world, or None.
type DecalInput = Sequence[Decal] | Sequence[Sequence[Decal]] | np.ndarray | AnyDeviceArray | None


def check_decal_outputs(settings: RenderSettings) -> None:
  """Raises ValueError for requested outputs the decal pass cannot read or write."""
  outputs = settings.outputs
  if outputs.hdr is not None and (outputs.hdr.dtype != "float32" or outputs.hdr.sqrt):
    raise ValueError("decals require a float32 linear outputs.hdr")
  if outputs.position is not None and outputs.position.dtype != "float32":
    raise ValueError("decals require a float32 outputs.position")
  if outputs.normal is not None and outputs.normal.dtype != "float32":
    raise ValueError("decals require a float32 outputs.normal")
  if outputs.roughness is not None and outputs.roughness.dtype != "float32":
    raise ValueError("decals require a float32 outputs.roughness: they write theirs into it")
  if outputs.roughness is not None and settings.taa_enabled():
    raise ValueError(
      'decals beside outputs.roughness need aa.mode="none": TAA moves the rays that place them, '
      "and the roughness output is the pixel centre's"
    )


def decal_table(decals: DecalInput, nworld: int) -> DecalTable | None:
  """`decals` as a (1 or nworld, k) table (None: no decal).

  Raises:
    TypeError: for something else than decals.
    ValueError: for another number of rows, or rows of different lengths.
  """
  if decals is None:
    return None
  if isinstance(decals, wp.array):
    if not wp.types.types_equal(decals.dtype, Decal):
      raise TypeError(f"decals Warp array must have dtype Decal, got {wp.types.type_repr(decals.dtype)}")
    table = decals
  elif isinstance(decals, np.ndarray):
    if not decals.size:
      return None
    table = wp.array(np.ascontiguousarray(decals), dtype=Decal, device="cpu")
  elif isinstance(decals, Sequence) and not isinstance(decals, (str, bytes)):
    if not len(decals):
      return None
    table = _of_sequence(decals)
    if table is None:
      return None
  else:
    raise TypeError(f"decals must be None, a sequence of Decal, ndarray, or Warp array, got {type(decals).__name__}")
  if table.ndim not in (1, 2):
    raise ValueError(f"decals array must be 1D or 2D, got {table.ndim}D")
  rows = table.reshape((1, table.shape[0])) if table.ndim == 1 else table
  if rows.shape[0] not in (1, nworld):
    raise ValueError(f"decals must have 1 or nworld ({nworld}) rows, got {rows.shape[0]}")
  return cast("DecalTable", rows) if rows.shape[1] else None


def _of_sequence(decals: Sequence[Decal] | Sequence[Sequence[Decal]]) -> AnyDeviceArray | None:
  """A (k,) or (m, k) host array of the decals of a sequence, or of a sequence of rows (None: rows
  without decals)."""
  if _is_decal(decals[0]):
    return wp.array(_checked(decals), dtype=Decal, device="cpu")
  rows: list[Sequence[Decal]] = []
  for row in decals:
    if not isinstance(row, Sequence) or isinstance(row, (str, bytes)):
      raise TypeError("decals must be a Decal sequence, (M, K) Decal sequence, ndarray, or Warp array")
    rows.append(row)
  if any(len(row) != len(rows[0]) for row in rows):
    raise ValueError("every per-world decal row must have the same length")
  if not len(rows[0]):
    return None
  flat = _checked([decal for row in rows for decal in row])
  return wp.array(flat, dtype=Decal, device="cpu").reshape((len(rows), len(rows[0])))


def _is_decal(value: object) -> bool:
  """Whether `value` is a `Decal` struct (Warp's struct instances have a type of their own)."""
  return getattr(value, "_cls", None) is Decal


def _checked(decals: Sequence[object]) -> list[Decal]:
  """`decals` as a list; TypeError when one is not a `Decal`."""
  if not all(_is_decal(d) for d in decals):
    raise TypeError("every entry of decals must be a Decal struct")
  return cast("list[Decal]", list(decals))


@final
class Decals:
  """The decals of one renderer; without any, it holds no buffer and launches nothing.

  Attributes:
    table: (1 or nworld, k) decals on the device, written in place by a table of the same shape
      (captured graphs keep reading it); None: no decal.
  """

  def __init__(self, rig: CameraRig, *, nworld: int, distorted: bool, device: wp.Device) -> None:
    """No decal yet; `distorted`: a per-world lens distortion is declared."""
    self.table: DecalTable | None = None
    self._rig = rig
    self._nworld = nworld
    self._distorted = distorted
    self._device = device
    self._passes: list[DecalPass] = []  # one of every camera when their sizes are equal, else one each
    self._sensor_sizes: wp.array[wp.vec2, [int]] | None = None  # per camera, for one pass of all
    self._whole_image: wp.array[int, [int]] | None = None  # 1: `_covers_image`, for one pass of all

  @property
  def active(self) -> bool:
    """Whether there is any decal."""
    return self.table is not None

  def set(self, table: DecalTable | None) -> bool:
    """Shows the decals of `table`; whether the device table was replaced (another shape)."""
    if table is None:
      replaced = self.table is not None
      self.table, self._passes = None, []
      return replaced
    if not self._passes:
      self._allocate()
    replaced = self.table is None or self.table.shape != table.shape
    if self.table is None or replaced:
      self.table = wp.empty(table.shape, dtype=Decal, device=self._device)
    wp.copy(self.table, table)
    return replaced

  def _allocate(self) -> None:
    """The passes' tile lists."""
    sizes = self._rig.sizes
    if len(sizes) == 1 or any(size != sizes[0] for size in sizes):
      self._passes = [DecalPass(self._device, self._nworld, w, h) for w, h in sizes]
      return
    ncam, (w, h) = len(sizes), sizes[0]
    self._passes = [DecalPass(self._device, self._nworld * ncam, w, h)]
    sensors = [self._sensor_size(c) for c in range(ncam)]
    whole = [int(self._covers_image(c)) for c in range(ncam)]
    self._sensor_sizes = wp.array(sensors, dtype=wp.vec2, device=self._device)
    self._whole_image = wp.array(whole, dtype=int, device=self._device)

  def _sensor_size(self, camera: int) -> tuple[float, float]:
    """The sensor size of `camera` at its image's aspect."""
    _, (width, height) = conformed(self._rig.specs[camera], self._rig.sizes[camera])
    return float(width), float(height)

  def _covers_image(self, camera: int) -> bool:
    """Whether a decal goes into every tile of `camera`: the tile bounds are a pinhole's."""
    spec = self._rig.specs[camera]
    pinhole = spec.projection == "perspective" and spec.distortion is None
    return not pinhole or self._distorted or self._rig.rays is not None

  def run(
    self,
    frame: Frame,
    buffers: Buffers,
    *,
    skip: wp.array[bool, [int]],
    worlds: wp.array[int, [int]],
  ) -> None:
    """Composites the decals onto the frame's linear HDR image (and its roughness output)."""
    if self.table is None:
      return
    hdr = cast("wp.array[wp.vec3, [int, int]]", buffers.flat["hdr"])
    position = cast("wp.array[wp.vec3, [int, int]]", buffers.flat["position"])
    normal = cast("wp.array[wp.vec3, [int, int]]", buffers.flat["normal"])
    found = buffers.flat.get("roughness")
    roughness = cast("wp.array[float, [int, int]]", found) if found is not None and found.dtype == wp.float32 else None
    rig = self._rig
    if self._sensor_sizes is not None and self._whole_image is not None:
      self._passes[0].apply_batched_flat(
        self.table,
        cam_pos=rig.pos,
        cam_rot=rig.rot,
        cam_fovy_deg=frame.camera_fovy,
        lens=rig.lens,
        sensor_sizes=self._sensor_sizes,
        conservative_flags=self._whole_image,
        ncam=len(rig.sizes),
        position=position,
        normal=normal,
        color_buf=hdr,
        roughness_buf=roughness,
        cam_intrinsics=frame.camera_intrinsics,
        world_skip=skip,
        worlds=worlds,
      )
      return
    for camera, tiles in enumerate(self._passes):
      if not rig.wants[camera] & WANT_RGB:
        continue
      (width, height), adr = rig.sizes[camera], rig.adr[camera]
      tiles.apply(
        self.table,
        cam_pos=rig.pos[:, camera],
        cam_rot=rig.rot[:, camera],
        cam_fovy_deg=frame.camera_fovy[:, camera],
        position=camera_view(position, adr=adr, width=width, height=height)[:, 0],
        normal=camera_view(normal, adr=adr, width=width, height=height)[:, 0],
        color_buf=camera_view(hdr, adr=adr, width=width, height=height)[:, 0],
        roughness_buf=None if roughness is None else camera_view(roughness, adr=adr, width=width, height=height)[:, 0],
        cam_intrinsics=frame.camera_intrinsics[:, camera],
        sensor_size=self._sensor_size(camera),
        conservative_full=self._covers_image(camera),
        world_skip=skip,
        worlds=worlds,
      )
