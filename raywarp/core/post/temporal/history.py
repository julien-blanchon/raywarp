"""Host side of the motion output's state: `History`, the per-world state a Renderer keeps between
frames (frame index, history length, previous poses and cameras).

Per frame, all on the device (no host synchronisation, graph-capturable): `begin` (the previous
poses' buffers), the render and `end` (the poses for the next frame, frame index and history
length += 1). A skipped world (one `Renderer.render(active=...)` does not list) keeps its outputs
and its state: its frame index, history length and previous poses and cameras (the per-world rows;
a table shared by every world moves on) stay; the Renderer restarts it (`reset`) when the world is
rendered again.
"""

from __future__ import annotations

import copy
from typing import TYPE_CHECKING, Final, cast, final

import warp as wp

from raywarp._warp_private import struct_vars
from raywarp.core.kernels.abi.features import Features
from raywarp.core.kernels.abi.structs import lens_coefficients
from raywarp.core.kernels.generic import device_generic
from raywarp.core.pipeline.frame import Frame
from raywarp.core.post.temporal.state import (
  TEMPORAL_MOTION16,
  TEMPORAL_TAA,
  PrevCamera,
  Temporal,
  halton_jitter,
  jitter_phases,
)

if TYPE_CHECKING:
  from shape_extensions import Int, IntVar

  from raywarp._base.dims import AnyDeviceArray

wp.set_module_options({"enable_backward": False, "default_grid_stride": False, "fast_math": True})

# The frame index wraps to 0 after FRAME_WRAP frames (it stays a non-negative int32: frame % 2
# picks the previous-depth slot).
FRAME_WRAP: Final = 1 << 30


@wp.kernel
@device_generic
def _keep_rows[T](
  # In:
  cur: wp.array2d[T],
  skip: wp.array1d[bool],
  # Out:
  prev: wp.array2d[T],
):
  """Copies row w of the pose table `cur` into `prev` unless world w is skipped (`skip`: (nworld,)
  or (1,) for all); a table shared by every world ((1, n)) is copied unless a (1,) `skip` skips
  all (a per-world `skip` always moves it on, as the module doc says)."""
  w, i = wp.tid()
  if (cur.shape[0] == 1 and skip.shape[0] > 1) or not skip[w % skip.shape[0]]:
    prev[w, i] = cur[w, i]


for _dtype in (wp.vec3, wp.mat33):
  wp.overload(_keep_rows, {"cur": wp.array2d[_dtype], "skip": wp.array1d[bool], "prev": wp.array2d[_dtype]})


@wp.kernel
def _keep_poses(
  # In:
  cur_pos: wp.array2d[wp.vec3],
  cur_rot: wp.array2d[wp.mat33],
  skip: wp.array1d[bool],
  # Out:
  prev_pos: wp.array2d[wp.vec3],
  prev_rot: wp.array2d[wp.mat33],
):
  """Fused pose-history copy: copies row w of `(cur_pos, cur_rot)` into `(prev_pos, prev_rot)`
  unless world w is skipped (`skip`: (nworld,) or (1,) for all); a table shared by every world
  ((1, n)) is copied unless a (1,) `skip` skips all."""
  w, i = wp.tid()
  if (cur_pos.shape[0] == 1 and skip.shape[0] > 1) or not skip[w % skip.shape[0]]:
    prev_pos[w, i] = cur_pos[w, i]
    prev_rot[w, i] = cur_rot[w, i]


@wp.kernel
def _end_frame(
  # In / Out:
  frame: wp.array1d[int],
  count: wp.array2d[int],
  reset_history: wp.array1d[wp.uint8],
  # In:
  skip: wp.array1d[bool],
):
  """One more frame of world w: frame index + 1 (wrapped at FRAME_WRAP), history length + 1
  (capped at FRAME_WRAP), and reset flag cleared; a skipped world's (`skip`: (nworld,) or (1,)
  for all) stay."""
  w = wp.tid()
  if skip[w % skip.shape[0]]:
    return
  frame[w] = (frame[w] + 1) % wp.static(FRAME_WRAP)
  for c in range(count.shape[1]):
    count[w, c] = wp.min(count[w, c] + 1, wp.static(FRAME_WRAP))
  reset_history[w] = wp.uint8(0)


@wp.kernel
def _reset(
  # In:
  mask: wp.array1d[bool],
  # Out:
  frame: wp.array1d[int],
  count: wp.array2d[int],
  reset_history: wp.array1d[wp.uint8],
):
  """Restarts the history of the masked worlds (all with an empty mask)."""
  w = wp.tid()
  if mask.shape[0] == 0 or mask[w]:
    frame[w] = 0
    for c in range(count.shape[1]):
      count[w, c] = 0
    reset_history[w] = wp.uint8(1)


@wp.kernel
def _ids32_to_mask(
  # In:
  ids: wp.array1d[wp.int32],
  # Out:
  mask: wp.array1d[bool],
):
  """Scatters 1D int32 world ids into a `(nworld,)` bool reset mask on device (zero host sync)."""
  w = ids[wp.tid()]
  if w >= 0 and w < mask.shape[0]:
    mask[w] = True


@wp.kernel
def _ids64_to_mask(
  # In:
  ids: wp.array1d[wp.int64],
  # Out:
  mask: wp.array1d[bool],
):
  """Scatters 1D int64 world ids into a `(nworld,)` bool reset mask on device (zero host sync)."""
  w = int(ids[wp.tid()])
  if w >= 0 and w < mask.shape[0]:
    mask[w] = True


def scatter_world_ids(
  ids: wp.array[wp.int32, [int]] | wp.array[wp.int64, [int]],
  mask: wp.array[bool, [int]],
) -> None:
  """Populates `(nworld,)` bool `mask` from a 1D int32/int64 device `ids` array (capturable)."""
  mask.zero_()
  if ids.shape[0] == 0:
    return
  kernel = _ids32_to_mask if ids.dtype == wp.int32 else _ids64_to_mask
  wp.launch(kernel, dim=ids.shape[0], inputs=[ids], outputs=[mask], device=mask.device)


@wp.kernel
def _update_jitter(
  # In:
  frame: wp.array1d[int],
  phases: int,
  # Out:
  jitter: wp.array1d[wp.vec2],
):
  """Each world's sub-pixel offset of this frame."""
  w = wp.tid()
  jitter[w] = halton_jitter(frame[w], phases)


# Change of a light's power in one frame, as a share of it, from which on it was switched: a smooth
# fade stays below.
_SWITCHED: Final = 0.25


@wp.kernel
def _detect_new_light(
  # In:
  active: wp.array2d[bool],
  color: wp.array2d[wp.vec3],
  strength: wp.array2d[float],
  env_intensity: wp.array1d[float],
  skip: wp.array1d[bool],
  # In / Out:
  prev: wp.array2d[float],
  # Out:
  new_light: wp.array1d[bool],
):
  """Finds the worlds where a light, or the sky (last column of `prev`), became brighter or darker
  by more than `_SWITCHED` of itself since the last frame."""
  w = wp.tid()
  if skip[w % skip.shape[0]]:
    return
  switched = bool(False)
  nlight = prev.shape[1] - 1
  for i in range(nlight + 1):
    power = env_intensity[w % env_intensity.shape[0]]
    if i < nlight:
      # Each has a row per world only where it is written per world.
      bright = strength[w % strength.shape[0], i] * wp.max(color[w % color.shape[0], i])
      power = wp.where(active[w % active.shape[0], i], bright, 0.0)
    if wp.abs(power - prev[w, i]) > wp.static(_SWITCHED) * wp.max(power, prev[w, i]):
      switched = True
    prev[w, i] = power
  new_light[w] = switched


@wp.kernel
def _detect_camera_cuts(
  # In:
  pos: wp.array2d[wp.vec3],
  rot: wp.array2d[wp.mat33],
  fovy: wp.array2d[float],
  prev: wp.array2d[PrevCamera],
  skip: wp.array1d[bool],
  cut_dist_sq: float,
  # In / Out:
  frame: wp.array1d[int],
  count: wp.array2d[int],
  auto_valid: wp.array2d[wp.int32],
  auto_view: wp.array1d[float],
):
  """Detects unambiguous single-frame camera cuts (forward axis jump >= 45 deg, up axis jump
  >= 90 deg, fovy jump > 2x, or scale-aware translation teleport when `cut_dist_sq > 0`) on device
  with zero host syncs (CUDA-graph capturable), skipping `skip[w]` worlds, and restarts that view's
  temporal count (and auto-exposure when present)."""
  w, c = wp.tid()
  if skip[w % skip.shape[0]] or count[w, c] == 0:
    return
  pr = prev[w, c].rot
  cr = rot[w, c]
  z_dot = cr[0, 2] * pr[0, 2] + cr[1, 2] * pr[1, 2] + cr[2, 2] * pr[2, 2]
  y_dot = cr[0, 1] * pr[0, 1] + cr[1, 1] * pr[1, 1] + cr[2, 1] * pr[2, 1]
  pf = prev[w, c].fovy
  cf = fovy[w % fovy.shape[0], c]
  fovy_jump = pf > 0.0 and cf > 0.0 and (cf > 2.0 * pf or pf > 2.0 * cf)
  pos_jump = cut_dist_sq > 0.0 and wp.length_sq(pos[w, c] - prev[w, c].pos) > cut_dist_sq
  if z_dot <= 0.70710678 or y_dot <= 0.0 or fovy_jump or pos_jump:
    count[w, c] = 0
    if count.shape[1] == 1:
      frame[w] = 0
    if auto_valid.shape[0] == count.shape[0] and auto_valid.shape[1] == count.shape[1]:
      auto_valid[w, c] = 0
      auto_view[c * count.shape[0] + w] = 0.0


@wp.kernel
def _store_cameras(
  # In:
  pos: wp.array2d[wp.vec3],
  rot: wp.array2d[wp.mat33],
  fovy: wp.array2d[float],
  intrinsics: wp.array2d[wp.vec4],
  distortion: wp.array2d[lens_coefficients],
  skip: wp.array1d[bool],
  # Out:
  prev: wp.array2d[PrevCamera],
):
  """Records camera c of world w (pose and projection) unless the world is skipped (`skip`:
  (nworld,) or (1,) for all)."""
  w, c = wp.tid()
  if skip[w % skip.shape[0]]:
    return
  record = PrevCamera()
  record.pos = pos[w, c]
  record.rot = rot[w, c]
  record.fovy = fovy[w % fovy.shape[0], c]
  record.intrinsics = intrinsics[w % intrinsics.shape[0], c]
  record.distortion = distortion[w % distortion.shape[0], c]
  prev[w, c] = record


def _dummy(dtype: type, ndim: int, device: wp.Device) -> AnyDeviceArray:
  """A (1, ..., 1) placeholder of a buffer not compiled in (any rank: the struct field's)."""
  return wp.zeros((1,) * ndim, dtype=dtype, device=device)


def _temporal[NWorld: IntVar, NPixel: IntVar](
  motion: wp.array[wp.vec2, [NWorld, NPixel]] | wp.array[wp.vec2h, [NWorld, NPixel]] | None,
  *,
  status: bool,
  shape: tuple[Int[NWorld], int, int],
  device: wp.Device,
) -> Temporal:
  """The `Temporal` struct for `shape` (worlds, cameras, camera pixels per world), the buffers not
  used (1, ..., 1) placeholders (`motion`: the "motion" output, None without it; `status`: its
  `flow_status` is written)."""
  nworld, ncam, total = shape

  def buffer(shape: tuple[int, ...], dtype: type, *, on: bool) -> AnyDeviceArray:
    """A zeroed `shape` buffer when compiled in (`on`), else the placeholder of its rank."""
    return wp.zeros(shape, dtype=dtype, device=device) if on else _dummy(dtype, len(shape), device)

  t = Temporal()
  t.frame = wp.zeros(nworld, dtype=int, device=device)
  t.count = wp.zeros((nworld, ncam), dtype=int, device=device)
  # The two previous-depth slots of the motion status's occlusion test (4 B per pixel, only with
  # `MotionOutput(status=True)`).
  t.gz = buffer((nworld, 2, total), wp.float16, on=status)
  is_half = motion is not None and wp.types.types_equal(motion.dtype, wp.vec2h)
  t.motion = (
    cast("wp.array[wp.vec2, [int, int]]", motion)
    if (motion is not None and not is_half)
    else cast("wp.array[wp.vec2, [int, int]]", _dummy(wp.vec2, 2, device))
  )
  t.motion16 = (
    cast("wp.array[wp.vec2h, [int, int]]", motion)
    if (motion is not None and is_half)
    else cast("wp.array[wp.vec2h, [int, int]]", _dummy(wp.vec2h, 2, device))
  )
  t.prev_camera = wp.zeros((nworld, ncam), dtype=PrevCamera, device=device)
  t.prev_instance_pos = _dummy(wp.vec3, 2, device)
  t.prev_instance_rot = _dummy(wp.mat33, 2, device)
  t.reset_history = wp.zeros(nworld, dtype=wp.uint8, device=device)
  t.new_light = wp.zeros(nworld, dtype=bool, device=device)
  t.jitter = wp.zeros(nworld, dtype=wp.vec2, device=device)
  t.jitter_phases = jitter_phases(1.0)
  t.flags = 0
  return t


@final
class History[NWorld: IntVar]:
  """The motion output's state of a Renderer (allocated when `Features.history`); the motion
  status's previous depths retain 4 B per pixel."""

  def __init__[NPixel: IntVar](
    self,
    f: Features,
    *,
    nworld: Int[NWorld],
    ncam: int,
    npixel: int,
    motion: wp.array[wp.vec2, [NWorld, NPixel]] | wp.array[wp.vec2h, [NWorld, NPixel]] | None,
    status: bool,
    device: wp.Device,
  ) -> None:
    """Allocates on `device` the state of Features `f` for these worlds and cameras, `npixel`
    pixels a world over all cameras (`motion`: the "motion" output, None without it; `status`:
    its `flow_status` output, which reads the previous depths)."""
    self.features = f
    self.motion: wp.array[wp.vec2, [int, int]] | wp.array[wp.vec2h, [int, int]] | None = motion
    self.motion_half = bool(motion is not None and wp.types.types_equal(motion.dtype, wp.vec2h))
    self.status = status
    self.nworld, self.ncam = nworld, ncam
    self.device = device
    self.npixel = npixel
    self.struct = _temporal(motion, status=status, shape=(nworld, ncam, npixel), device=device)
    # Before a first frame the previous cameras are its own (filled by `begin`).
    self._cameras_known = False
    self._light_power: wp.array[float, [NWorld, int]] | None = None  # each light's and the sky's, last frame
    self._jitter_nonzero = False
    self._prev: dict[str, AnyDeviceArray] = {}
    self._centres: History[NWorld] | None = None
    self._no_jitter = wp.zeros_like(self.struct.jitter)
    self._centre_depths: wp.array[wp.float16, [NWorld, int, int]] | None = None
    self._no_mask = wp.zeros(0, dtype=bool, device=device)
    self._no_skip = wp.zeros(1, dtype=bool, device=device)
    self._no_auto_valid = wp.zeros((0, 0), dtype=wp.int32, device=device)
    self._no_auto_view = wp.zeros(0, dtype=float, device=device)

  def pixel_centres(self, *, status: bool) -> History[NWorld]:
    """This state for the frame's unshifted rays (`core/pipeline/stages/geometry.py`): the same
    poses, frame counts and motion buffer, no shift. With `status`, the previous depths of the
    occlusion test are its own: the image compares those of its shifted rays."""
    if self._centres is None:
      self._centres = copy.copy(self)
      self._centres.struct = Temporal()
    if status and self._centre_depths is None:
      self._centre_depths = wp.zeros_like(self.struct.gz)
    t = self._centres.struct
    for name in struct_vars(t):
      setattr(t, name, getattr(self.struct, name))
    t.jitter, t.flags = self._no_jitter, self.struct.flags & ~TEMPORAL_TAA
    if self._centre_depths is not None:
      t.gz = self._centre_depths
    return self._centres

  def adopt[NPixel: IntVar](
    self,
    f: Features,
    motion: wp.array[wp.vec2, [NWorld, NPixel]] | wp.array[wp.vec2h, [NWorld, NPixel]] | None,
    *,
    status: bool,
    npixel: int,
  ) -> bool:
    """Takes the Features `f` when this state's buffers serve them (the same "motion" output
    `motion` and its `status`, the same number of pixels); False: a new History is needed."""
    if motion is not self.motion or status != self.status or npixel != self.npixel:
      return False
    self.features = f
    return True

  def _prev_of(self, name: str, a: AnyDeviceArray) -> AnyDeviceArray:
    """The previous-frame copy of frame array `a` (allocated on first use as a copy: a first frame
    is its own previous one, no motion)."""
    prev = self._prev.get(name)
    if prev is None or prev.shape != a.shape or prev.dtype != a.dtype:
      prev = self._prev[name] = wp.clone(a, device=self.device)
      if name == "instance_pos":
        self.struct.prev_instance_pos = prev
      elif name == "instance_rot":
        self.struct.prev_instance_rot = prev
    return prev

  def _poses(self, frame: Frame) -> dict[str, AnyDeviceArray]:
    """The frame's poses kept for the next frame (the instances': motion), by name."""
    return {"instance_pos": frame.instance_pos, "instance_rot": frame.instance_rot}

  def begin[NCam: IntVar](
    self,
    frame: Frame,
    camera_pos: wp.array[wp.vec3, [NWorld, NCam]],
    camera_rot: wp.array[wp.mat33, [NWorld, NCam]],
    *,
    taa: bool = False,
    scale: float = 1.0,
    auto_valid: wp.array[wp.int32, [int, int]] | None = None,
    auto_view: wp.array[float, [int]] | None = None,
    world_skip: wp.array[bool, [int]] | None = None,
    cut_dist: float = 0.0,
    static_cameras: bool = False,
    lights_vary: bool = False,
  ) -> None:
    """Before the render: previous-pose buffers, automatic hard camera-cut detection, switched
    lights (`lights_vary`: their emission is written between frames), per-world TAA Halton jitter
    and temporal flags (`scale`: the traced image's size over the outputs')."""
    for name, a in self._poses(frame).items():
      self._prev_of(name, a)
    if not self._cameras_known:
      # A first frame reprojects through its own cameras (no motion).
      self._store_cameras(frame, camera_pos, camera_rot, skip=self._no_skip)
    elif not static_cameras:
      skip = self._no_skip if world_skip is None else world_skip
      wp.launch(
        _detect_camera_cuts,
        dim=(self.nworld, self.ncam),
        inputs=[
          camera_pos,
          camera_rot,
          frame.camera_fovy,
          self.struct.prev_camera,
          skip,
          float(cut_dist * cut_dist) if cut_dist > 0.0 else 0.0,
          self.struct.frame,
          self.struct.count,
          self._no_auto_valid if auto_valid is None else auto_valid,
          self._no_auto_view if auto_view is None else auto_view,
        ],
        device=self.device,
      )
    if lights_vary:
      if self._light_power is None:
        self._light_power = wp.zeros((self.nworld, frame.light_active.shape[1] + 1), dtype=float, device=self.device)
      wp.launch(
        _detect_new_light,
        dim=self.nworld,
        inputs=[
          frame.light_active,
          frame.light_color,
          frame.light_strength,
          frame.env_intensity,
          self._no_skip if world_skip is None else world_skip,
          self._light_power,
        ],
        outputs=[self.struct.new_light],
        device=self.device,
      )
    self.struct.flags = (TEMPORAL_TAA if taa else 0) | (TEMPORAL_MOTION16 if self.motion_half else 0)
    if taa:
      self.struct.jitter_phases = jitter_phases(scale)
      wp.launch(
        _update_jitter,
        dim=self.nworld,
        inputs=[self.struct.frame, self.struct.jitter_phases],
        outputs=[self.struct.jitter],
        device=self.device,
      )
      self._jitter_nonzero = True
    elif self._jitter_nonzero:
      self.struct.jitter.zero_()
      self._jitter_nonzero = False

  def _store_cameras[NCam: IntVar](
    self,
    frame: Frame,
    camera_pos: wp.array[wp.vec3, [NWorld, NCam]],
    camera_rot: wp.array[wp.mat33, [NWorld, NCam]],
    *,
    skip: wp.array[bool, [int]],
  ) -> None:
    """The frame's cameras (pose, field of view, intrinsics) as the previous ones, but the skipped
    worlds' (`skip`: (nworld,) or (1,) for all)."""
    wp.launch(
      _store_cameras,
      dim=(self.nworld, self.ncam),
      inputs=[camera_pos, camera_rot, frame.camera_fovy, frame.camera_intrinsics, frame.camera_distortion, skip],
      outputs=[self.struct.prev_camera],
      device=self.device,
    )
    self._cameras_known = True

  def end[NCam: IntVar](
    self,
    frame: Frame,
    camera_pos: wp.array[wp.vec3, [NWorld, NCam]],
    camera_rot: wp.array[wp.mat33, [NWorld, NCam]],
    *,
    world_skip: wp.array[bool, [int]],
  ) -> None:
    """After the render: poses and cameras for the next frame, frame index and history length of
    the worlds not skipped (`world_skip`: the renderer's (nworld,) or (1,) skip table)."""
    t = self.struct
    pos, rot = frame.instance_pos, frame.instance_rot
    if pos.size and rot.size and pos.shape == rot.shape:
      wp.launch(
        _keep_poses,
        dim=pos.shape,
        inputs=[pos, rot, world_skip],
        outputs=[self._prev["instance_pos"], self._prev["instance_rot"]],
        device=self.device,
      )
    else:
      for name, a in self._poses(frame).items():
        if a.size:
          wp.launch(_keep_rows, dim=a.shape, inputs=[a, world_skip], outputs=[self._prev[name]], device=self.device)
    self._store_cameras(frame, camera_pos, camera_rot, skip=world_skip)
    wp.launch(_end_frame, dim=self.nworld, inputs=[t.frame, t.count, t.reset_history, world_skip], device=self.device)

  def reset(self, worlds: wp.array[bool, [NWorld]] | None) -> None:
    """Restarts the history (frame index, history length, reset flag) of the masked worlds
    (None: all).

    Raises:
      ValueError: when `worlds` is not a (nworld,) bool array on the renderer's device.
    """
    if worlds is not None and (worlds.dtype != wp.bool or worlds.shape != (self.nworld,) or worlds.device != self.device):
      raise ValueError(
        f"reset_history needs a ({self.nworld},) bool array on {self.device}, "
        f"got {worlds.dtype} {worlds.shape} on {worlds.device}"
      )
    mask = self._no_mask if worlds is None else worlds
    wp.launch(
      _reset,
      dim=self.nworld,
      inputs=[mask, self.struct.frame, self.struct.count, self.struct.reset_history],
      device=self.device,
    )
