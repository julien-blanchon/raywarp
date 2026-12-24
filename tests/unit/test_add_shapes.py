"""`SceneBuilder.add_shapes`: the instances and errors of one `add_instances` per shape."""

import numpy as np
import pytest

from raywarp.scene import Material, SceneBuilder
from raywarp.scene.model.types import NO_MESH, InstanceFlags, InstanceKind, MaterialId, MeshId

DEFAULT = int(InstanceFlags.DEFAULT)
SPHERE = (InstanceKind.SPHERE, NO_MESH, MaterialId(0), (1.0, 1.0, 1.0), DEFAULT)
BOX = (InstanceKind.BOX, NO_MESH, MaterialId(1), (1.0, 2.0, 3.0), DEFAULT)
COUNTS = [1, 3, 1]


def builder() -> SceneBuilder:
  b = SceneBuilder()
  b.add_material(Material())
  b.add_material(Material(base_metalness=1.0))
  return b


def xforms() -> np.ndarray:
  out = np.tile(np.eye(4), (sum(COUNTS), 1, 1))
  out[:, :3, 3] = np.random.default_rng(0).normal(size=(len(out), 3))
  return out


def add(b: SceneBuilder, shapes: list, x: np.ndarray, *, together: bool) -> None:
  paths, labels, bodies = [f"/p{i % 4}" for i in range(len(x))], ["", "a", "b", "a", ""], ["/b", None, "/b"]
  if together:
    b.add_shapes(shapes, COUNTS, x, paths=paths, bodies=bodies, labels=labels)
    return
  first = 0
  for (kind, mesh, material, size, flags), n, body in zip(shapes, COUNTS, bodies, strict=True):
    at = slice(first, first := first + n)
    b.add_instances(
      kind, xforms=x[at], mesh=mesh, material=material, size=size, flags=flags, paths=paths[at], body=body, labels=labels[at]
    )


def test_same_instances() -> None:
  one, many = builder(), builder()
  for b, together in ((one, False), (many, True)):
    add(b, [SPHERE, BOX, SPHERE], xforms(), together=together)
  a, c = one.build().instances.arrays(), many.build().instances.arrays()
  assert a.keys() == c.keys()
  for name in a:
    np.testing.assert_array_equal(a[name], c[name], err_msg=name)
    assert a[name].dtype == c[name].dtype


@pytest.mark.parametrize(
  ("wrong", "word"),
  [
    ("mesh", "mesh 7"),
    ("material", "material 9"),
    ("size", "non-negative"),
    ("flags", "sets bits"),
    ("nan", "must be finite"),
    ("overflow", "finite float32"),
    ("affine", "affine"),
  ],
)
def test_same_errors(wrong: str, word: str) -> None:
  shapes, x = [SPHERE, BOX, SPHERE], xforms()
  match wrong:
    case "mesh":
      shapes[1] = (InstanceKind.MESH, MeshId(7), *BOX[2:])
    case "material":
      shapes[1] = (*BOX[:2], MaterialId(9), *BOX[3:])
    case "size":
      shapes[1] = (*BOX[:3], (1.0, -1.0, 1.0), DEFAULT)
    case "flags":
      shapes[1] = (*BOX[:4], 1 << 30)
    case "nan":
      x[2, 0, 0] = np.nan
    case "overflow":
      x[2, 0, 0] = 1e60
    case _:
      x[2, 3, 0] = 0.5
  errors = []
  for together in (False, True):
    with pytest.raises(ValueError, match=rf"add_instances (box|mesh): .*{word}") as error:
      add(builder(), shapes, x, together=together)
    errors.append(str(error.value))
  assert errors[0] == errors[1]


def test_lengths_that_differ_are_an_error() -> None:
  b, x = builder(), xforms()
  with pytest.raises(ValueError, match="5 transforms"):
    b.add_shapes([SPHERE], [4], x, paths=["/p"] * 5, bodies=[None], labels=None)
  with pytest.raises(ValueError, match="5 transforms"):
    b.add_shapes([SPHERE, BOX], [4, 1], x, paths=["/p"] * 5, bodies=[None], labels=None)
  assert b.ninstance == 0
