"""Indirect light read beside walls thinner than a probe cell: no light of the other side."""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest
import warp as wp

from raywarp.core.shade.gi import cube as gi_cube
from raywarp.core.shade.gi import kernels as gi_kernels


def _pack_wall_ch(d_pos: float, d_neg: float) -> int:
  sp = int(np.clip(np.floor(d_pos * gi_cube.WALL_STEPS), 0, gi_cube.WALL_STEPS))
  sn = int(np.clip(np.floor(d_neg * gi_cube.WALL_STEPS), 0, gi_cube.WALL_STEPS))
  return (sp << 8) | sn


@wp.kernel
def _eval_ambient_batch(
  c: gi_cube.Cube,
  pts: wp.array1d[wp.vec3],
  nrms: wp.array1d[wp.vec3],
  outs: wp.array1d[wp.vec3],
  res: wp.array1d[wp.vec4],
):
  i = wp.tid()
  res[i] = gi_cube.ambient(c, 0, pts[i], nrms[i], outs[i])


@wp.kernel
def _eval_ao_batch(
  c: gi_cube.Cube,
  qs: wp.array1d[wp.vec3],
  dirs: wp.array1d[wp.vec3],
  out: wp.array1d[float],
):
  i = wp.tid()
  out[i] = gi_cube.directional_ao_tex(c, qs[i], dirs[i])


type Walls = np.ndarray


def _across(walls: Walls, axis: int, split: float) -> None:
  """A wall between the texels 1 and 2 of an axis, `split` of a texel after the first."""
  first, second = (tuple([slice(None)] * (2 - axis) + [i] + [slice(None)] * axis) for i in (1, 2))
  walls[(*first, axis)] = _pack_wall_ch(split, 1.0)
  walls[(*second, axis)] = _pack_wall_ch(1.0, 1.0 - split)


def _thin(walls: Walls) -> None:
  _across(walls, 0, 0.37)


def _diagonal(walls: Walls) -> None:
  """The plane x + y = 3.5."""
  walls[:, 1, 1, 0] = walls[:, 1, 1, 1] = _pack_wall_ch(0.5, 1.0)
  walls[:, 1, 2, 0] = walls[:, 2, 1, 1] = _pack_wall_ch(1.0, 0.5)


def _wall_and_ceiling(walls: Walls) -> None:
  _across(walls, 0, 0.25)
  _across(walls, 2, 0.80)


def _beside_a_solid(walls: Walls) -> None:
  _across(walls, 0, 0.5)
  walls[:, :, 1, 3] = 0x00FF | (1 << gi_cube.SOLID_SHIFT)


def _middle(walls: Walls) -> None:
  _across(walls, 0, 0.5)


def _pleat(walls: Walls) -> None:
  _across(walls, 0, 0.12)
  _across(walls, 1, 0.50)


@pytest.mark.parametrize(
  ("build", "planar", "bright", "points", "normal"),
  [
    # Nearer to the bright texel than to the dark one, on the dark side of the wall.
    (_thin, True, lambda i, _: i < 2, [(1.95, 2.0, 1.0)], (0.0, 0.0, 1.0)),
    (_diagonal, True, lambda i, j: i + j <= 2, [(1.85, 1.85, 1.0), (2.10, 1.65, 1.0), (1.65, 2.10, 1.0)], (0.0, 0.0, 1.0)),
    (_wall_and_ceiling, False, lambda i, _: i < 2, [(1.84, 2.0, 2.25)], (0.0, 0.0, -1.0)),
    # A little behind the plane fitted to a curved wall.
    (_beside_a_solid, None, lambda i, _: i < 2, [(1.92, 2.0, 2.0)], (1.0, 0.0, 0.0)),
    # Facing a wall of the next cell, nearer than the step away from the surface.
    (_middle, True, lambda i, _: i >= 2, [(1.4, 2.0, 2.0)], (1.0, 0.0, 0.0)),
    # In a pleat of a curtain: the way out of the wall must not lead back through it.
    (_pleat, False, lambda i, _: i >= 2, [(1.92, 2.75, 2.0)], (-0.28, -0.96, 0.0)),
  ],
  ids=["thin", "diagonal", "wall and ceiling", "beside a solid", "ahead", "pleat"],
)
def test_no_light_leaks_through_a_wall(
  build: Callable[[Walls], None],
  planar: bool | None,
  bright: Callable[[np.ndarray, np.ndarray], np.ndarray],
  points: list[tuple[float, float, float]],
  normal: tuple[float, float, float],
) -> None:
  """All texels on one side of the wall are bright, all on the other black: a point on the black
  side gets exactly nothing. `planar`: whether one plane describes the walls of the cell."""
  dev = wp.get_device("cpu")
  ct = gi_cube.CubeTexture((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2), 6, dev, cell=0.5)
  nx, ny, nz = ct.struct.counts
  walls = np.full((nz, ny, nx, 4), 0xFFFF, dtype=np.uint16)
  walls[..., 3] = 0x00FF  # open sight, not inside, not compact
  build(walls)
  ct.wall_array().assign(walls)
  ct.set_walls()
  if planar is not None:
    assert bool(int(ct.svopp.numpy()[1, 1, 1]) >> 31) == planar

  tex = np.zeros(ct.staging().shape, dtype=np.float16)
  tiles = ct.struct.tiles
  j, i = np.indices((ny, nx))
  for face in range(6):
    y0, z0 = (face // tiles) * ny, (face % tiles) * nz
    tex[z0 : z0 + nz, y0 : y0 + ny, :nx, :3] = np.where(bright(i, j), 100.0, 0.0)[None, ..., None]
  ct.staging().assign(tex)
  ct.struct.texture.copy_from(ct.staging())

  n = len(points)
  at = wp.array(np.asarray(points, np.float32) / float(ct.struct.inv_cell[0]), dtype=wp.vec3, device=dev)
  outward = np.tile(np.asarray(normal, np.float32), (n, 1))
  out = wp.array(outward / np.linalg.norm(outward, axis=1, keepdims=True), dtype=wp.vec3, device=dev)
  res = wp.zeros(n, dtype=wp.vec4, device=dev)
  wp.launch(_eval_ambient_batch, dim=n, inputs=[ct.struct, at, out, out], outputs=[res], device=dev)
  assert float(res.numpy()[:, :3].max()) == 0.0, res.numpy()


def test_compact_solids_rejects_45deg_wall_and_accepts_sofa() -> None:
  """A sofa (one long axis, low) is a compact solid; a diagonal wall two texels thick is not."""
  dev = wp.get_device("cpu")
  nz, ny, nx = 20, 24, 24
  walls = np.full((nz, ny, nx, 4), 0xFFFF, dtype=np.uint16)
  walls[..., 3] = 0x00FF
  inside_flag = 0x00FF | (1 << gi_cube.INSIDE_BIT) | (1 << gi_cube.FILLED_BIT)
  # 1. 45-degree diagonal wall: i + j in {22, 23}, all z in [0, 19] (long in Z and along (1,-1,0))
  for k in range(nz):
    for j in range(ny):
      for i in range(nx):
        if i + j in (22, 23):
          walls[k, j, i, 3] = inside_flag
  # 2. Horizontal sofa: x in [2, 16] (15 texels > 10), y in [2, 6], z in [1, 5]
  walls[1:6, 2:7, 2:17, 3] = inside_flag

  w_arr = wp.array(walls, dtype=wp.uint16, device=dev)
  wp.launch(gi_kernels.compact_solids, dim=(nz, ny, nx), outputs=[w_arr], device=dev)
  out = w_arr.numpy()[..., 3]
  cmp_mask = (np.right_shift(out, gi_cube.COMPACT_BIT) & 1) != 0
  # Sofa centre must be compact; 45-degree wall centre must NOT be compact!
  assert cmp_mask[3, 4, 9]
  assert not cmp_mask[10, 11, 11]
  assert not cmp_mask[10, 12, 11]


def test_directional_ao_is_trilinear() -> None:
  """`directional_ao_tex` interpolates the faces a direction looks at between the 8 texels around a
  point, and is 1 without an occlusion texture."""
  dev = wp.get_device("cpu")
  ct = gi_cube.CubeTexture((0.0, 0.0, 0.0), (1.0, 1.0, 1.0), (2, 2, 2), 6, dev, cell=0.5)
  nz, ny, nx = ct.ao.shape[:3]
  rng = np.random.default_rng(42)
  ao = np.full((nz, ny, nx, 8), 255, dtype=np.uint8)
  ao[..., :6] = rng.integers(40, 256, size=(nz, ny, nx, 6), dtype=np.uint8)
  ct.ao.assign(ao)

  qs = rng.uniform(0.5, nx - 0.5, size=(16, 3)).astype(np.float32)
  dirs = rng.normal(size=(16, 3)).astype(np.float32)
  dirs /= np.linalg.norm(dirs, axis=1, keepdims=True)
  inputs = [wp.array(qs, dtype=wp.vec3, device=dev), wp.array(dirs, dtype=wp.vec3, device=dev)]
  got = wp.zeros(16, dtype=float, device=dev)
  wp.launch(_eval_ao_batch, dim=16, inputs=[ct.struct, *inputs], outputs=[got], device=dev)
  np.testing.assert_array_equal(got.numpy(), 1.0)

  ct.set_ao()
  want = np.zeros(16)
  for n, (q, d) in enumerate(zip(qs, dirs, strict=True)):
    base = np.floor(q - 0.5).astype(int)
    t = q - 0.5 - base
    faces = [2 * a + int(d[a] < 0.0) for a in range(3)]
    for corner in np.ndindex(2, 2, 2):
      x, y, z = np.minimum(base + np.array(corner), [nx - 1, ny - 1, nz - 1])
      weight = np.prod(np.where(corner, t, 1.0 - t))
      want[n] += weight * float(ao[z, y, x, faces] @ d**2) / 255.0
  wp.launch(_eval_ao_batch, dim=16, inputs=[ct.struct, *inputs], outputs=[got], device=dev)
  np.testing.assert_allclose(got.numpy(), want, atol=1.5e-2)
