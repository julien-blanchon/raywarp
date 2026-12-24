"""Contact AO above `MAX_PROXIES` moving instances: the kept proxies do not depend on the order the
threads run in."""

from __future__ import annotations

from typing import Final

import numpy as np
import pytest
import warp as wp
from conftest import required

import raywarp as rw
from raywarp.core.shade.ao import contact

_SIDE: Final = 46  # 2,116 spheres


@pytest.fixture(
  params=["cpu", pytest.param("cuda:0", marks=pytest.mark.skipif(not wp.is_cuda_available(), reason="needs CUDA"))]
)
def crowd(request):
  """A renderer over a field of moving spheres of two sizes, seen from above by two worlds."""
  b = rw.SceneBuilder()
  grey = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=1.0))
  b.add_instance("plane", size=(20.0, 20.0, 0.0), material=grey)
  for k in range(_SIDE * _SIDE):
    x, y = (k % _SIDE - 0.5 * _SIDE) * 0.2, (k // _SIDE - 0.5 * _SIDE) * 0.2
    size = 0.08 if k % 7 == 0 else 0.03
    b.add_instance("sphere", size=(size, 0.0, 0.0), material=grey, xform=np.c_[np.eye(3), [x, y, size]], path=f"/ball_{k}")
  scene = b.build().with_lighting(rw.Lighting(ambient=(0.5, 0.5, 0.5)))
  settings = rw.RenderSettings().replace(
    {"gi.enabled": False, "lighting.contact_ao": 1.0, "exposure.mode": "manual", "performance.traversal": "software"}
  )
  r = rw.Renderer(
    rw.upload(scene, request.param),
    nworld=2,
    cameras=[rw.CameraSpec(fovy=60.0)],
    resolution=(160, 160),
    settings=settings,
    per_world=rw.PerWorld(pose=["/ball_*"]),
  )
  r.camera_pose.fill_(wp.transformf((0.0, 0.0, 9.0), wp.quat_identity()))
  yield r
  r.close()


def _cell(position) -> tuple[int, int]:
  """The place in the field, a sphere every 0.2 m."""
  return round(float(position[0]) * 5.0), round(float(position[1]) * 5.0)


def test_the_kept_proxies_are_the_largest_in_instance_order(crowd) -> None:
  """Every large sphere is kept, the small ones fill the budget exactly, and the slots follow the
  instances: they followed the threads, and the small ones left a part of the budget empty."""
  crowd.render()
  proxies = required(crowd._display.proxies)  # noqa: SLF001
  assert proxies.raw_count == _SIDE * _SIDE > contact.MAX_PROXIES
  ids = proxies._instances.ids.numpy()  # noqa: SLF001
  place = {_cell(crowd.scene.init_pose.pos[i]): k for k, i in enumerate(ids)}
  for world in range(2):
    centre, half = proxies.proxies.centre.numpy()[world], proxies.proxies.half.numpy()[world]
    assert len(half) == contact.MAX_PROXIES and (half[:, 0] > 0.0).all()
    assert (half[:, 0] > 0.05).sum() == len(range(0, _SIDE * _SIDE, 7))
    order = [place[_cell(c)] for c in centre]
    assert order == sorted(order)


def test_the_same_seed_gives_the_same_image(crowd) -> None:
  """Two renders of the crowd are equal bit by bit (one in ten pixels differed)."""
  images = []
  for _ in range(4):
    crowd.reset_worlds()
    images.append(required(crowd.render().rgb).numpy().copy())
  for image in images[1:]:
    np.testing.assert_array_equal(image, images[0])
