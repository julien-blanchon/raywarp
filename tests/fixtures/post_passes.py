"""The bloom and decal passes on plain (nworld, height, width) images, as a renderer of one camera
runs them."""

from __future__ import annotations

import numpy as np
import warp as wp

from raywarp.core.kernels.abi.structs import WANT_RGB, Lens
from raywarp.core.post.decals import Decal, DecalPass
from raywarp.core.post.display import bloom
from raywarp.core.post.exposure import source

wp.set_module_options({"enable_backward": False})


def _lens(device: wp.Device) -> wp.array:
  """One camera whose image starts at pixel 0 and is displayed."""
  lens = Lens()
  lens.wants = WANT_RGB
  lens.exposure = 1.0
  return wp.array([lens], dtype=Lens, device=device)


@wp.kernel
def _add(mip: wp.array3d[wp.vec4h], width: int, height: int, scale: float, image: wp.array3d[wp.vec3]) -> None:
  """Adds the bloom `mip` to the image, as the display does."""
  world, y, x = wp.tid()
  u = (float(x) + 0.5) * float(mip.shape[2]) / float(width)
  v = (float(y) + 0.5) * float(mip.shape[1]) / float(height)
  image[world, y, x] += bloom.sample_bilinear(mip, world, u, v) * scale


def apply_bloom(image: np.ndarray, *, strength: float, karis: bool = True) -> np.ndarray:
  """The linear images (nworld, height, width, 3) with their bloom (threshold 1, knee 0.5)."""
  device = wp.get_device("cpu")
  nworld, height, width, _ = image.shape
  src = source.Source()
  src.kind = source.HDR
  src.hdr = wp.array(image.reshape(nworld, -1, 3), dtype=wp.vec3, device=device)
  src.exposure = wp.ones(1, dtype=float, device=device)
  src.lens = _lens(device)
  src.worlds = wp.zeros(0, dtype=int, device=device)
  scale = wp.ones((nworld, 1), dtype=float, device=device)
  pyramid = bloom.Bloom(device, nworld, width, height)
  mip = pyramid.extract_source(src, (width, height), scale, 0, nworld, karis=karis)
  out = wp.array(image, dtype=wp.vec3, device=device)
  wp.launch(_add, dim=out.shape, inputs=[mip, width, height, strength / pyramid.levels], outputs=[out], device=device)
  return out.numpy()


def apply_decals(
  decals: wp.array[Decal],
  *,
  cam_pos: wp.array,
  cam_rot: wp.array,
  cam_fovy_deg: wp.array,
  position: wp.array,
  normal: wp.array,
  color_buf: wp.array,
  roughness_buf: wp.array | None = None,
  world_skip: wp.array | None = None,
  worlds: wp.array | None = None,
) -> None:
  """Paints `decals` in place on the (nworld, height, width) images of one pinhole camera, whose
  pose is given per world."""
  nworld, height, width = color_buf.shape
  device = color_buf.device

  def flat(image: wp.array) -> wp.array:
    """The images as the renderer's buffers hold them: (nworld, pixels)."""
    return image.reshape((nworld, height * width))

  DecalPass(device, nworld, width, height).apply(
    decals,
    cam_pos=cam_pos.reshape((-1, 1)),
    cam_rot=cam_rot.reshape((-1, 1)),
    cam_fovy_deg=cam_fovy_deg.reshape((-1, 1)),
    lens=_lens(device),
    sensor_sizes=wp.zeros(1, dtype=wp.vec2, device=device),
    conservative_flags=wp.zeros(1, dtype=int, device=device),
    cam=0,
    position=flat(position),
    normal=flat(normal),
    color_buf=flat(color_buf),
    roughness_buf=None if roughness_buf is None else flat(roughness_buf),
    world_skip=world_skip,
    worlds=worlds,
  )
