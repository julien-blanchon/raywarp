"""What `SceneBuilder` refuses, naming the field, and the memory its image decoding takes."""

from __future__ import annotations

import dataclasses
import math
import subprocess
import sys
import tracemalloc

import numpy as np
import pytest

pytest.importorskip("hypothesis")

from hypothesis import given
from hypothesis import strategies as st

import raywarp as rw
from raywarp.scene.images import blob
from raywarp.scene.images import decode as imaging
from raywarp.scene.model import checks
from raywarp.scene.model.material import Material, OpenPbrExtras, RaywarpExt
from raywarp.scene.model.tables import Meshes, Textures
from raywarp.scene.model.types import (
  NO_MESH,
  AlphaMode,
  Camera,
  ImageId,
  MaterialFlags,
  MaterialId,
  Slot,
  TextureId,
  TextureRef,
)

TRI = np.array([[0, 1, 2]])
POINTS = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32)


# Threads -------------------------------------------------------------------------------------


def test_threads_are_checked():
  """None is the CPU count (at most MAX_THREADS); a count below 1 raises."""
  assert 1 <= blob.worker_count(None) <= blob.MAX_THREADS and blob.worker_count(3) == 3
  b = rw.SceneBuilder()
  b.add_texture(np.zeros((2, 2, 4), np.uint8))
  for threads in (0, -1):
    with pytest.raises(ValueError, match="at least 1"):
      b.build(threads=threads)


# Decode memory -------------------------------------------------------------------------------


def test_decodes_in_flight_stay_within_the_budget(monkeypatch):
  """Images in work never hold more than `DECODE_BYTES`; a larger image decodes alone."""
  sizes = [64, 32, 128, 16, 64, 8, 8, 8]
  arrays = [np.full((n, n, 4), i, np.uint8) for i, n in enumerate(sizes)]
  images = [(source, imaging.probe(source), False) for source in (imaging.ImageSource(array=a) for a in arrays)]
  need = {id(source): blob.decode_bytes(info, 1) for source, info, _ in images}
  budget = 2 * blob.decode_bytes(images[0][1], 1)  # the 128 x 128 image needs twice as much
  monkeypatch.setattr(blob, "DECODE_BYTES", budget)
  held: list[int] = []
  decode = blob._decode

  def tracked(source, info, *, mips, fold):
    """`_decode`, with the bytes the image reserves."""
    held.append(need[id(source)])
    assert sum(held) <= max(budget, need[id(source)])
    return decode(source, info, mips=mips, fold=fold)

  monkeypatch.setattr(blob, "_decode", tracked)
  for i, image in enumerate(blob.decode_all(images, mips=False, threads=1)):
    assert image.levels[0].shape[0] == sizes[i] and int(image.levels[0][0, 0, 0]) == i
    held.remove(need[id(images[i][0])])
  assert held == []


# Peak RSS above the baseline while one image decodes, sampled every millisecond (ru_maxrss would
# include the import-time peak), and its reserved bytes.
_PEAK_SCRIPT = """
import sys, threading, time
from raywarp.scene.images import blob
from raywarp.scene.images import decode as imaging
def rss():
  with open("/proc/self/statm") as f:
    return int(f.read().split()[1]) * 4096
source = imaging.ImageSource(path=sys.argv[1], max_size=int(sys.argv[2]))
info = imaging.probe(source)
warm = imaging.ImageSource(path=sys.argv[3])  # loads the decoders (their code is not the budget)
imaging.decode_base(warm, imaging.probe(warm))
base, peak, done = rss(), [0], threading.Event()
def sample():
  while not done.is_set():
    peak[0] = max(peak[0], rss())
    time.sleep(0.001)
thread = threading.Thread(target=sample)
thread.start()
list(blob.decode_all([(source, info, False)], mips=False, threads=1))
done.set()
thread.join()
print(peak[0] - base, blob.decode_bytes(info, 1))
"""


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="reads /proc/self/statm")
def test_decode_budget_covers_downscaled_images(tmp_path):
  """A downscaled image reserves the bytes of its full-size decode, not of its stored size."""
  from PIL import Image

  path = tmp_path / "big.png"
  rng = np.random.default_rng(3)
  Image.fromarray(rng.integers(0, 255, (2048, 2048, 4), dtype=np.uint8)).save(path)
  Image.fromarray(np.zeros((8, 8, 4), np.uint8)).save(tmp_path / "warm.png")
  argv = [sys.executable, "-c", _PEAK_SCRIPT, str(path), "128", str(tmp_path / "warm.png")]
  out = subprocess.run(argv, capture_output=True, text=True, check=True)
  peak, estimate = (int(v) for v in out.stdout.split())
  stored = 128 * 128 * 4
  assert estimate > 100 * stored  # from the 2048^2 source, not the 128^2 result
  assert peak <= estimate, (peak, estimate)


def test_mesh_pools_beyond_int32_addresses_fail(monkeypatch):
  """Pool rows past the int32 addresses of `Meshes` fail at build (the limit lowered to 2 rows)."""
  from raywarp.scene.build import mesh_pool

  monkeypatch.setattr(mesh_pool, "_INT32_MAX", 2)
  b = rw.SceneBuilder()
  b.add_mesh(POINTS, TRI)
  with pytest.raises(ValueError, match="beyond int32"):
    b.build()


# Builder boundary checks -----------------------------------------------------------------------


def test_bad_lights_fail_at_add_light():
  """Physical light values are checked where they are given."""
  b = rw.SceneBuilder()
  cases = [
    ({"color": (math.nan, 1.0, 1.0)}, "color must be finite"),
    ({"color": (-1.0, 1.0, 1.0)}, "non-negative"),
    ({"color": (1.0, 1.0)}, "shape"),
    ({"intensity": -1.0}, "intensity"),
    ({"exposure": math.inf}, "exposure"),
    ({"color_temperature": 0.0}, "color_temperature"),
    ({"radius": -0.1}, "radius"),
    ({"shaping": rw.scene.Shaping(cone_angle=200.0)}, "cone_angle"),
    ({"shaping": rw.scene.Shaping(cone_softness=1.5)}, "cone_softness"),
    ({"xform": np.full((3, 4), math.inf)}, "xform"),
    ({"xform": np.c_[2.0 * np.eye(3), np.zeros(3)]}, "orthonormal"),
    ({"meters_per_unit": 0.0}, "meters_per_unit"),
    ({"ext": rw.scene.LightExt(range=0.0)}, "ext.range"),
  ]
  for kwargs, message in cases:
    with pytest.raises(ValueError, match=message):
      b.add_light(rw.Light(kind=rw.scene.LightKind.SPHERE, **kwargs))  # pyrefly: ignore[bad-argument-type] (bad values on purpose)
  with pytest.raises(ValueError, match="positive width and height"):
    b.add_light(rw.Light(kind=rw.scene.LightKind.RECT, intensity=1.0, width=0.0, height=1.0))
  with pytest.raises(ValueError, match="not a LightKind"):
    b.add_light(rw.Light(kind=42))  # pyrefly: ignore[bad-argument-type] (bad value on purpose)
  assert (
    b.add_light(
      rw.Light(
        kind=rw.scene.LightKind.SPHERE, intensity=1.0, radius=0.0, shaping=rw.scene.Shaping(cone_angle=math.degrees(0.5))
      )
    )
    == 0
  )


def test_bad_materials_fail_at_add_material():
  """Every input out of range, bad extensions and unbound textures fail, naming the field."""
  b = rw.SceneBuilder()
  blend = RaywarpExt(alpha_mode=AlphaMode.BLEND)
  cases = [
    (Material(specular_roughness=1.5), "specular_roughness"),
    (Material(base_metalness=-0.1), "base_metalness"),
    (Material(base_weight=1.1), "base_weight"),
    (Material(geometry_opacity=math.nan, ext=blend), "geometry_opacity"),
    (Material(base_color=(1.0, math.inf, 1.0)), "base_color"),
    (Material(base_color=(1.2, 0.5, 0.5)), "base_color"),
    (Material(specular_color=(0.5, -0.1, 0.5)), "specular_color"),
    (Material(emission_color=(-1.0, 0.0, 0.0)), "emission_color"),
    (Material(emission_luminance=-1.0), "emission_luminance"),
    (Material(specular_weight=-0.5), "specular_weight"),
    (Material(specular_ior=0.0), "specular_ior"),
    (Material(coat_ior=-1.0), "coat_ior"),
    (Material(ext=RaywarpExt(alpha_mode=7)), "alpha_mode"),  # pyrefly: ignore[bad-argument-type]  # deliberately invalid
    (Material(ext=RaywarpExt(alpha_cutoff=0.0)), "alpha_cutoff"),
    (Material(ext=RaywarpExt(occlusion_strength=-0.5)), "occlusion_strength"),
    (Material(ext=RaywarpExt(flags=1 << 20)), "flags"),
    (Material(geometry_opacity=0.5), "BLEND or MASK"),
    (Material(coat_weight=0.5, ext=RaywarpExt(flags=MaterialFlags.COAT_GLTF)), "coat_ior 1.5"),
    (Material(extras=OpenPbrExtras(fuzz_weight=2.0)), "fuzz_weight"),
    (Material(extras=OpenPbrExtras(transmission_scatter_anisotropy=-1.01)), "transmission_scatter_anisotropy"),
    (Material(extras=OpenPbrExtras(specular_roughness_anisotropy=-0.5)), "specular_roughness_anisotropy"),
    (Material(extras=OpenPbrExtras(thin_film_ior=0.0)), "thin_film_ior"),
    (Material(extras=OpenPbrExtras(transmission_scatter=(1.0, -1.0, 1.0))), "transmission_scatter"),
    (Material(extras=OpenPbrExtras(textures=(("base_color", TextureRef(TextureId(0))),))), "without a Slot"),
    (Material(extras=OpenPbrExtras(textures=(("nope", TextureRef(TextureId(0))),))), "without a Slot"),
    (Material().with_texture(Slot.BASE_COLOR, TextureRef(TextureId(3))), "texture 3"),
  ]
  for mat, message in cases:
    with pytest.raises(ValueError, match=message):
      b.add_material(mat)
  tex = b.add_texture(np.zeros((2, 2, 4), np.uint8))
  with pytest.raises(ValueError, match="channel"):
    b.add_material(Material().with_texture(Slot.BASE_METALNESS, TextureRef(tex, channel=5)))
  with pytest.raises(ValueError, match="BLEND or MASK"):
    b.add_material(Material().with_texture(Slot.GEOMETRY_OPACITY, TextureRef(tex, channel=3)))
  with pytest.raises(ValueError, match="sorted by slot"):
    b.add_material(Material(textures=((Slot.SPECULAR_ROUGHNESS, TextureRef(tex)), (Slot.BASE_COLOR, TextureRef(tex)))))
  assert b.add_material(Material().with_texture(Slot.BASE_COLOR, TextureRef(tex))) == 0
  coated = Material(coat_weight=0.5, coat_ior=1.5, ext=RaywarpExt(flags=MaterialFlags.COAT_GLTF))
  extras = OpenPbrExtras(fuzz_weight=0.5, textures=(("geometry_coat_normal", TextureRef(tex)),))
  assert b.add_material(coated) == 1 and b.add_material(Material(extras=extras)) == 2


def test_bad_instances_fail_at_add_instance():
  """Mesh / material ids not added, NaN transforms and negative sizes fail at add_instance."""
  b = rw.SceneBuilder()
  mesh = b.add_mesh(POINTS, TRI)
  cases = [
    ({"kind": "mesh"}, "mesh -1 is not one of the 1"),
    ({"kind": "mesh", "mesh": 5}, "mesh 5"),
    ({"kind": "box", "material": 0}, "material 0"),
    ({"kind": "box", "size": (-1.0, 1.0, 1.0)}, "size"),
    ({"kind": "box", "xform": np.full((3, 4), math.nan)}, "xform"),
    ({"kind": "box", "color": (1.0, 1.0, 1.0)}, "color"),
    ({"kind": "box", "flags": 1 << 12}, "flags"),
    ({"kind": "blob"}, "not one of"),
  ]
  for kwargs, message in cases:
    with pytest.raises(ValueError, match=message):
      b.add_instance(**kwargs)  # pyrefly: ignore[bad-argument-type] (bad values on purpose)
  assert b.add_instance("mesh", mesh=mesh) == 0


@pytest.mark.parametrize(
  ("points", "tris", "attrs", "message"),
  [
    (POINTS, np.zeros((0, 3), np.int32), {}, "at least one triangle"),
    (np.full((3, 3), math.nan), TRI, {}, "NaN"),
    (POINTS, TRI, {"normals": np.full((3, 3), math.inf)}, "NaN"),
    (POINTS, [[2**32, 1, 2]], {}, "triangle index out of range"),  # wraps to vertex 0 in int32
    (POINTS, [[-(2**32), 1, 2]], {}, "triangle index out of range"),
    (POINTS, [[1.5, 1, 2]], {}, "indices must be integers"),
    (POINTS, [[math.nan, 1, 2]], {}, "indices must be integers"),
    (np.zeros((6, 2), np.float32), TRI, {}, "rows of 3 values"),  # 12 values would read as 4 points
    (POINTS, [[0, 1], [2, 0], [1, 2]], {}, "rows of 3 values"),  # 6 indices would read as 2 triangles
    (POINTS, TRI, {"normals": [[0, 0, 1]], "normal_idx": np.full((1, 3), 2**32)}, "normals index out of range"),
    (POINTS, TRI, {"normals": [[0, 0, 1]], "normal_idx": np.zeros((2, 3), np.int32)}, "corner indices must have shape"),
    (POINTS, TRI, {"uvs": [[0, 0]], "uv_idx": np.zeros((0, 3), np.int32)}, "corner indices must have shape"),
    (POINTS, TRI, {"uvs1": [[0, 0]], "uv1_idx": np.zeros((2, 3), np.int32)}, "corner indices must have shape"),
    (POINTS, TRI, {"colors": [[1, 1, 1]], "color_idx": np.zeros((2, 3), np.int32)}, "corner indices must have shape"),
  ],
)
def test_bad_meshes_fail_at_add_mesh(points, tris, attrs, message):
  """A refused mesh leaves nothing behind: the next one is stored whole, at index 0."""
  b = rw.SceneBuilder()
  with pytest.raises(ValueError, match=message):
    b.add_mesh(points, tris, **attrs)
  assert b.add_mesh(POINTS, TRI, normals=[[0, 0, 1]], normal_idx=[[0, 0, 0]]) == 0
  stored = b.build().meshes.get(0)
  np.testing.assert_array_equal(stored.tris, TRI)
  np.testing.assert_array_equal(stored.normals[stored.normal_idx], [[[0, 0, 1]] * 3])


def test_mesh_parts_check_their_ids_and_keep_empty_parts():
  b = rw.SceneBuilder()
  for part in ([], [1], [-1], [0, 0], [0.5]):
    with pytest.raises(ValueError, match="tri_part"):
      b.add_mesh_parts(POINTS, TRI, tri_part=part, nparts=1)
  with pytest.raises(ValueError, match="nparts"):
    b.add_mesh_parts(POINTS, TRI, nparts=0)
  assert b.add_mesh_parts(POINTS, TRI, nparts=3) == [0, NO_MESH, NO_MESH]
  assert b.add_mesh_parts(POINTS, TRI, tri_part=[1], nparts=2)[0] == NO_MESH


def test_a_repeated_mesh_is_found_without_a_copy_of_its_payload():
  points = np.arange(300_000).astype(np.float32).reshape(-1, 3)
  triangles = np.arange(99_999).astype(np.int32).reshape(-1, 3)
  b = rw.SceneBuilder()
  mesh = b.add_mesh(points, triangles)
  tracemalloc.start()
  try:
    assert b.add_mesh(points, triangles) == mesh
    _, peak = tracemalloc.get_traced_memory()
  finally:
    tracemalloc.stop()
  assert peak < points.nbytes


def test_stored_corner_tables_expand_without_memory_when_no_mesh_has_them():
  """A corner table no mesh has reads back as one read-only -1; a partial one is row-aligned."""
  b = rw.SceneBuilder()
  b.add_mesh(POINTS, TRI)
  b.add_mesh(POINTS + 1.0, TRI, uvs1=[[0, 0], [1, 0]], uv1_idx=[[0, 1, 0]])
  meshes = b.build().meshes
  arrays = {name: np.asarray(getattr(meshes, name)) for name in ("tris", "tri_adr", "tri_num", "uv1_num", "color_num")}
  restored = Meshes.expanded_rows({**arrays, **meshes.stored_rows()})
  assert restored["color_idx"].shape == (2, 3) and restored["color_idx"].strides == (0, 0)
  assert (restored["color_idx"] == -1).all() and not np.asarray(restored["color_idx"]).flags["WRITEABLE"]
  np.testing.assert_array_equal(restored["uv1_idx"], [[-1, -1, -1], [0, 1, 0]])


_LARGEST = np.asarray(np.finfo(np.float32).max, np.float64).item()


@pytest.mark.parametrize("rows", [3, 4])
@pytest.mark.parametrize("offset", [(4.0, -5.0, 6.0), (_LARGEST, -_LARGEST, 0.0)])
def test_instance_transforms_are_stored_as_given(rows, offset):
  """Scale, reflection and the largest float32 values are kept, for one instance and a batch."""
  matrix = np.diag(np.array([-2.0, 3.0, 0.5, 1.0]))
  matrix[:3, 3] = offset
  b = rw.SceneBuilder()
  assert b.add_instance("box", xform=matrix[:rows]) == 0
  assert b.add_instances("box", xforms=np.stack([matrix, np.eye(4)])[:, :rows]) == range(1, 3)
  assert b.add_instances("box", xforms=np.zeros((0, rows, 4))) == range(3, 3)
  np.testing.assert_array_equal(b.instance_xforms(), np.stack([matrix[:3], matrix[:3], np.eye(4)[:3]]).astype(np.float32))


@pytest.mark.parametrize(
  ("at", "value"), [((0, 3), 1e40), ((3, 0), 0.1), ((3, 3), 2.0), ((3, 0), math.nan), ((3, 2), math.inf)]
)
def test_a_transform_that_cannot_be_stored_is_refused(at, value):
  """Past float32, or a last row other than (0, 0, 0, 1) beyond rounding: refused, nothing added."""
  matrix = np.eye(4)
  matrix[at] = value
  b = rw.SceneBuilder()
  with pytest.raises(ValueError, match="xform"):
    b.add_instance("box", xform=matrix)
  with pytest.raises(ValueError, match="xform"):
    b.add_instances("box", xforms=matrix[None])
  assert b.ninstance == 0
  drift = np.eye(4)
  drift[3] = (1e-7, -1e-7, 2e-7, 1.0 - 1e-7)  # USD's matrix products
  assert b.add_instance("box", xform=drift) == 0 and b.add_instances("box", xforms=drift[None]) == range(1, 2)


def test_transform_shapes_are_checked():
  """One instance takes one matrix, a batch exactly one leading axis: nothing is cut or repeated."""
  b = rw.SceneBuilder()
  single: list[tuple[int, ...]] = [(2, 3, 4), (3, 5), (6, 4)]
  for shape in single:
    with pytest.raises(ValueError, match=r"xform.*shape"):
      b.add_instance("box", xform=np.ones(shape))
  for shape in ((3, 4), (2, 3, 5), (2, 6, 4), (1, 2, 3, 4), (0, 3, 5)):
    with pytest.raises(ValueError, match=r"xforms.*shape"):
      b.add_instances("box", xforms=np.ones(shape))
  assert b.ninstance == 0


def test_image_levels_are_views_of_the_stored_mips():
  """The mips share the read-only blob; a level that is not stored raises."""
  b = rw.SceneBuilder()
  b.add_texture(np.full((4, 4, 4), 17, np.uint8))
  b.add_texture(np.full((2, 2, 4), 209, np.uint8))
  images = b.build(mips=True, threads=1).images
  for image, value in ((0, 17), (-1, 209)):
    last = images.level(image, int(images.levels[image]) - 1)
    assert last.shape == (1, 1, 4) and (last == value).all() and np.shares_memory(last, images.data)
    with pytest.raises(ValueError, match="read-only"):
      last[0, 0, 0] = 123
    for level in (-1, int(images.levels[image])):
      with pytest.raises(IndexError, match="mip"):
        images.level(image, level)


def test_finite_attributes_drops_broken_pools_for_adapters():
  """The adapters' helper drops a non-finite pool with its index (reported) and keeps the rest."""
  from raywarp.scene.build.mesh_pool import MeshAttributes, finite_attributes

  report = rw.scene.LoadReport()
  attrs = MeshAttributes(normals=np.full((3, 3), math.nan), uvs=np.zeros((3, 2)))
  kept = finite_attributes(attrs, report, "/M", source="newton.Mesh")
  assert kept.get("normals") is None and kept.get("normal_idx") is None and kept.get("uvs") is not None
  assert report.dropped["newton.Mesh.normals.non_finite"] == 1
  b = rw.SceneBuilder()
  with pytest.raises(ValueError, match="NaN"):
    b.add_mesh(POINTS, TRI, **attrs)
  assert b.add_mesh(POINTS, TRI, **kept) == 0


def test_bad_cameras_and_environments_fail_at_add():
  """Camera and environment values are checked where they are given."""
  b = rw.SceneBuilder()
  cam = Camera(xform=np.eye(4)[:3])
  for change, message in [
    ({"focal_length": 0.0}, "focal_length"),
    ({"vertical_aperture": -1.0}, "vertical_aperture"),
    ({"near": 1.0, "far": 0.5}, "far"),
    ({"xform": np.full((3, 4), math.nan)}, "xform"),
    ({"projection": 4}, "projection"),
    ({"fstop": -2.0}, "fstop"),
  ]:
    with pytest.raises(ValueError, match=message):
      b.add_camera("cam", dataclasses.replace(cam, **change))  # pyrefly: ignore[bad-argument-type] (bad values on purpose)
  assert b.add_camera("cam", cam) == 0
  with pytest.raises(ValueError, match="color"):
    b.add_environment(rw.scene.EnvironmentLight(color=(1.0, -1.0, 1.0)))
  with pytest.raises(ValueError, match="texture 2"):
    b.add_environment(rw.scene.EnvironmentLight(texture=TextureId(2)))
  with pytest.raises(ValueError, match="rotation"):
    b.add_environment(rw.scene.EnvironmentLight(rotation=np.full((3, 3), math.nan)))


def test_bad_textures_and_images_fail_at_add():
  """Unknown wraps / color spaces, size limits below 1 and unusable arrays fail at add_texture."""
  b = rw.SceneBuilder()
  img = np.zeros((2, 2, 4), np.uint8)
  with pytest.raises(ValueError, match="wrap"):
    b.add_texture(img, wrap=("repeat", "spiral"))
  with pytest.raises(ValueError, match="colorspace"):
    b.add_texture(img, colorspace="no_such_space")
  with pytest.raises(ValueError, match="outputs only"):
    b.add_texture(img, colorspace="srgb_rec709_display")
  with pytest.raises(ValueError, match="max_size"):
    b.add_texture(img, max_size=0)
  with pytest.raises(ValueError, match="image 4"):
    b.add_texture(ImageId(4))
  for bad, message in [
    (np.zeros((2, 2, 4), np.uint16), "uint8 or floating"),
    (np.full((2, 2, 3), math.nan, np.float32), "finite"),
    (np.zeros((2, 2, 5), np.uint8), "shape"),
    (np.zeros((0, 2, 4), np.uint8), "shape"),
  ]:
    with pytest.raises(ValueError, match=message):
      b.add_texture(bad)
  assert b.add_texture(img, wrap=("clamp", "mirror")) == 0


@given(value=st.floats(allow_nan=True, allow_infinity=True), low=st.floats(-10.0, 10.0), span=st.floats(0.0, 10.0))
def test_in_range_accepts_exactly_finite_values_in_range(value, low, span):
  """`checks.in_range` accepts a value iff it is finite and in [low, low + span]."""
  high = low + span
  if math.isfinite(value) and low <= value <= high:
    assert checks.in_range("v", value, "test", low=low, high=high) == value
  else:
    with pytest.raises(ValueError, match="must be in"):
      checks.in_range("v", value, "test", low=low, high=high)


def test_lighting_rejects_bad_lights_when_made():
  """A bad light fails when the `Lighting` is made, not in the upload."""
  with pytest.raises(ValueError, match="intensity"):
    rw.Lighting([rw.Light.point((0.0, 0.0, 3.0), intensity=math.nan)])
  with pytest.raises(ValueError, match="xform"):
    rw.Lighting([rw.Light.spot((0.0, math.inf, 0.0), (0.0, 0.0, -1.0))])


def test_scatter_anisotropy_takes_openpbr_s_signed_range():
  """OpenPBR 1.1.1: a Henyey-Greenstein g in [-1, 1]; the roughness anisotropies in [0, 1]."""
  b = rw.SceneBuilder()
  for g in (-1.0, 1.0):
    b.add_material(Material(extras=OpenPbrExtras(transmission_scatter_anisotropy=g)))


def test_material_lookup_rejects_an_id_not_added():
  """A negative id must not name the last material."""
  b = rw.scene.SceneBuilder()
  m = b.add_material(Material(name="a"))
  assert b.material(m).name == "a"
  for bad in (-1, 1):
    with pytest.raises(ValueError, match="material"):
      b.material(MaterialId(bad))


def test_table_columns_reject_unknown_names():
  """A stale column name raises instead of leaving the column empty."""
  Textures.from_columns({"image": [0], "colorspace": [0], "wrap": [[0, 0]]})
  with pytest.raises(KeyError, match="wraps"):
    Textures.from_columns({"image": [0], "colorspace": [0], "wraps": [[0, 0]]})
  with pytest.raises(KeyError, match="names"):
    Textures.from_columns({"image": [0]}, {"names": ["t"]})


def test_scene_camera_names_the_cameras_on_a_miss():
  """`Scene.camera` of an unknown name raises a KeyError listing the cameras."""
  b = rw.scene.SceneBuilder()
  b.add_camera("/cam", Camera(xform=np.eye(4, dtype=np.float32)[:3]))
  scene = b.build()
  assert scene.camera("/cam").focal_length == Camera(xform=np.eye(4)[:3]).focal_length
  with pytest.raises(KeyError, match="/cam"):
    scene.camera("/other")
