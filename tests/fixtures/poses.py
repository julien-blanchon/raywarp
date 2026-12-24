"""Transforms, poses and small pieces of a scene that many tests place by hand."""

from __future__ import annotations

import numpy as np
import warp as wp

import raywarp as rw
from raywarp.core.kernels.abi.structs import WANT_DEPTH, WANT_RGB, Lens
from raywarp.scene.model.types import MaterialId
from raywarp.scene.model.xform import quat_from_matrix

type Vec3 = tuple[float, float, float]


def at(pos: Vec3 = (0.0, 0.0, 0.0), scale: Vec3 = (1.0, 1.0, 1.0)) -> np.ndarray:
  """A 3x4 transform: scaled by `scale`, moved to `pos`."""
  return np.c_[np.diag(np.array(scale)), pos].astype(np.float32)


def look_at(eye: Vec3, target: Vec3) -> np.ndarray:
  """The 3x4 transform of a camera at `eye` that looks at `target`, z up."""
  forward = np.subtract(target, eye).astype(np.float64)
  forward /= np.sqrt(forward @ forward)
  right = np.cross(forward, (0.0, 0.0, 1.0) if abs(forward[2]) < 0.99 else (0.0, 1.0, 0.0))
  right /= np.sqrt(right @ right)
  return np.c_[right, np.cross(right, forward), -forward, eye].astype(np.float32)


def look_at_pose(eye: Vec3, target: Vec3) -> np.ndarray:
  """`look_at` as position and quaternion: (x, y, z, qx, qy, qz, qw)."""
  return np.array([*eye, *quat_from_matrix(look_at(eye, target)[:, :3].astype(np.float64))], np.float32)


def add_box(b: rw.SceneBuilder, lo: Vec3, hi: Vec3, material: MaterialId) -> None:
  """Adds the box between two corners."""
  low, high = np.asarray(lo), np.asarray(hi)
  half = (high - low) / 2
  b.add_instance("box", size=tuple(half.tolist()), xform=at(tuple(((low + high) / 2).tolist())), material=material)


def rgb8(image: wp.array | None) -> np.ndarray:
  """The color of a uint8 or packed image as float32, 3 channels last."""
  assert image is not None
  raw = image.numpy()
  raw = raw.view(np.uint8).reshape(*raw.shape, 4) if raw.dtype == np.uint32 else raw
  return raw[..., :3].astype(np.float32)


def make_lens(adr: int = 0, wants: int = WANT_RGB | WANT_DEPTH, zfar: float = 100.0, proj: int = 0) -> Lens:
  """A lens row without distortion, aperture or rolling shutter."""
  lens = Lens()
  lens.projection = proj
  lens.sensorsize = wp.vec2(0.0, 0.0)
  lens.znear, lens.zfar = 0.01, zfar
  lens.exposure = lens.focus_distance = 1.0
  lens.adr, lens.wants = adr, wants
  lens.aperture_radius = lens.rolling_shutter = 0.0
  return lens
