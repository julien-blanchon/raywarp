"""Reference float64 integral of a disk or ellipse light for the area-light tests: no Warp.

`ellipse_form_factor` gives F = (1 / pi) int max(cos_r, 0) max(cos_l, 0) / d^2 dA of a one-sided
planar emitter seen from a receiver point: a light of radiance L gives it the irradiance pi L F.
Optional `clips` keep the part of the emitter where m . q + o > 0 (a straight occluder edge): the
visible share of a shadowed light is F(clipped) / F(whole).

The ellipse is integrated in its unit-disk coordinates: the receiver's horizon and every clip are
straight lines there, so phi is split at the angles where a line crosses the rim or two lines cross
inside it, and rho runs over the part of each ray inside every half-plane. Each piece is smooth:
Gauss-Legendre quadrature converges fast.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence

import numpy as np

type Vec = np.ndarray | Sequence[float]
type Clip = tuple[Vec, float]


def _gauss(n: int) -> tuple[np.ndarray, np.ndarray]:
  """Gauss-Legendre nodes and weights on [0, 1]."""
  x, w = np.polynomial.legendre.leggauss(n)
  return 0.5 * (x + 1.0), 0.5 * w


def _breaks(alpha: np.ndarray, lin: np.ndarray) -> list[float]:
  """Angles in the unit disk where a line alpha_k + lin_k . (x, y) = 0 crosses the rim, or two
  lines cross inside the disk."""
  out = []
  for al, (p, q) in zip(alpha, lin, strict=True):
    r = math.hypot(p, q)
    if abs(al) < r:
      t0, h = math.atan2(q, p), math.acos(-al / r)
      out += [t0 - h, t0 + h]
  for i in range(len(alpha)):
    for j in range(i + 1, len(alpha)):
      det = lin[i, 0] * lin[j, 1] - lin[i, 1] * lin[j, 0]
      if det != 0.0:
        x = (-alpha[i] * lin[j, 1] + alpha[j] * lin[i, 1]) / det
        y = (-alpha[j] * lin[i, 0] + alpha[i] * lin[j, 0]) / det
        if x * x + y * y < 1.0:
          out.append(math.atan2(y, x))
  return out


def ellipse_form_factor(  # noqa: PLR0913  # the receiver, the emitter's frame and semi-axes, the clips
  point: Vec,
  normal: Vec,
  center: Vec,
  axis_x: Vec,
  axis_y: Vec,
  a: float,
  b: float,
  *,
  emit: Vec,
  clips: Sequence[Clip] = (),
  n: int = 48,
) -> float:
  """Form factor of the ellipse of semi-axes `a` along unit `axis_x` and `b` along unit `axis_y`,
  emitting along the unit normal `emit`, seen from `point` with unit `normal`, over the part where
  every clip's m . q + o > 0."""
  p, nr, c, ex, ey = (np.asarray(v, np.float64) for v in (point, normal, center, axis_x, axis_y))
  facing = float((p - c) @ np.asarray(emit, np.float64))
  if facing <= 0.0:
    return 0.0
  planes = [(nr, -float(nr @ p)), *((np.asarray(m, np.float64), float(o)) for m, o in clips)]
  alpha = np.array([m @ c + o for m, o in planes])
  lin = np.array([[a * (m @ ex), b * (m @ ey)] for m, _ in planes])
  cuts = sorted({t % (2.0 * math.pi) for t in _breaks(alpha, lin)})
  bounds = [*cuts, cuts[0] + 2.0 * math.pi] if cuts else [0.0, 2.0 * math.pi]
  xs, ws = _gauss(n)
  total = 0.0
  for lo, hi in itertools.pairwise(bounds):
    if hi <= lo:
      continue
    phi = lo + (hi - lo) * xs
    beta = lin[:, :1] * np.cos(phi) + lin[:, 1:] * np.sin(phi)  # (k, n)
    with np.errstate(divide="ignore", invalid="ignore"):
      root = -alpha[:, None] / beta
    r_lo = np.where(beta > 0.0, root, 0.0).max(axis=0)
    r_hi = np.where(beta < 0.0, root, 1.0).min(axis=0)
    r_hi = np.where(np.any((beta == 0.0) & (alpha[:, None] <= 0.0), axis=0), 0.0, r_hi)
    r_lo, r_hi = np.clip(r_lo, 0.0, 1.0), np.clip(r_hi, 0.0, 1.0)
    r_hi = np.maximum(r_hi, r_lo)
    rho = r_lo[:, None] + (r_hi - r_lo)[:, None] * xs  # (n phi, n rho)
    q = c + (a * rho * np.cos(phi)[:, None])[..., None] * ex + (b * rho * np.sin(phi)[:, None])[..., None] * ey - p
    d2 = np.einsum("ijd,ijd->ij", q, q)
    f = np.maximum(q @ nr, 0.0) / (d2 * d2) * (a * b * rho)
    total += float(np.einsum("ij,ij,i->", f, (r_hi - r_lo)[:, None] * ws, (hi - lo) * ws))
  return total * facing / math.pi
