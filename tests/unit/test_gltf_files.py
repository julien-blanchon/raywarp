"""glTF files: accessors, materials, extensions, and clear errors for broken ones."""

from __future__ import annotations

import base64
import io
import json
import re
from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import raywarp as rw
from raywarp.formats.gltf import load as load_gltf
from raywarp.formats.gltf import reader as gltf_reader
from raywarp.formats.gltf import to_scene as gltf_to_scene
from raywarp.formats.gltf.reader import Gltf, convert_pil_image, decode_pil_array
from raywarp.integrations.mujoco import from_gltf as mj_from_gltf
from raywarp.scene.model.types import AlphaMode, MaterialFlags, Slot, Wrap


def _png_bytes_16bit(values: np.ndarray) -> bytes:
  buf = io.BytesIO()
  Image.fromarray(values.astype(np.uint16)).save(buf, format="PNG")
  return buf.getvalue()


def _png_bytes(rgba: tuple[int, int, int, int], size: tuple[int, int] = (2, 2)) -> bytes:
  buf = io.BytesIO()
  Image.new("RGBA", size, rgba).save(buf, format="PNG")
  return buf.getvalue()


def _minimal_gltf(tmp_path: Path, *, extra: dict[str, object] | None = None) -> Path:
  verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
  uvs = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], dtype=np.float32)
  idx = np.array([0, 1, 2], dtype=np.uint16)
  raw = verts.tobytes() + uvs.tobytes() + idx.tobytes()
  b64 = base64.b64encode(raw).decode("ascii")
  doc: dict[str, object] = {
    "asset": {"version": "2.0"},
    "buffers": [{"uri": f"data:application/octet-stream;base64,{b64}", "byteLength": len(raw)}],
    "bufferViews": [
      {"buffer": 0, "byteOffset": 0, "byteLength": verts.nbytes},
      {"buffer": 0, "byteOffset": verts.nbytes, "byteLength": uvs.nbytes},
      {"buffer": 0, "byteOffset": verts.nbytes + uvs.nbytes, "byteLength": idx.nbytes},
    ],
    "accessors": [
      {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
      {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC2"},
      {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
    ],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TEXCOORD_0": 1}, "indices": 2, "material": 0}]}],
    "nodes": [{"mesh": 0}],
    "scenes": [{"nodes": [0]}],
    "scene": 0,
  }
  if extra:
    doc.update(extra)
  path = tmp_path / "test.gltf"
  path.write_text(json.dumps(doc))
  return path


def _minimal_gltf_dict() -> dict[str, object]:
  pos = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32).tobytes()
  uri = "data:application/octet-stream;base64," + base64.b64encode(pos).decode("ascii")
  return {
    "asset": {"version": "2.0"},
    "buffers": [{"uri": uri, "byteLength": len(pos)}],
    "bufferViews": [{"buffer": 0, "byteOffset": 0, "byteLength": len(pos)}],
    "accessors": [
      {
        "bufferView": 0,
        "componentType": 5126,
        "count": 3,
        "type": "VEC3",
        "min": [0.0, 0.0, 0.0],
        "max": [1.0, 1.0, 0.0],
      }
    ],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "material": 0}]}],
    "materials": [{"name": "M0"}],
    "nodes": [{"name": "N0", "mesh": 0}],
    "scenes": [{"nodes": [0]}],
    "scene": 0,
  }


def test_gltf_embedded_and_data_uri_16bit_png_not_clamped_to_white(tmp_path: Path) -> None:
  """16-bit greyscale PNGs in GLB/data-URIs scale by 1/65535 instead of clamping >255 to 255."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  raw16 = np.array([[0, 16384], [32768, 65535]], dtype=np.uint16)
  png16 = _png_bytes_16bit(raw16)

  # Direct helper check
  with Image.open(io.BytesIO(png16)) as im:
    assert im.mode == "I;16"
    arr = decode_pil_array(im)
    assert arr.dtype == np.float32 and arr.shape == (2, 2, 1)
    np.testing.assert_allclose(arr[..., 0], raw16 / 65535.0, atol=1e-5)
    rgb8 = np.asarray(convert_pil_image(im, "RGB"))
    assert rgb8.dtype == np.uint8 and rgb8.shape == (2, 2, 3)
    np.testing.assert_array_equal(rgb8[..., 0], [[0, 64], [128, 255]])

  # Embedded GLB image (bufferView) through to_scene.py
  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  blob = bytearray(doc.binary_blob())
  blob += b"\0" * (-len(blob) % 4)
  bv_idx = len(doc.bufferViews)
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(png16)))
  blob += png16
  doc.buffers[0].byteLength = len(blob)
  doc.set_binary_blob(bytes(blob))
  doc.images[0] = pygltflib.Image(bufferView=bv_idx, mimeType="image/png")
  glb_out = tmp_path / "i16_embedded.glb"
  doc.save_binary(str(glb_out))

  scene = rw.formats.gltf.load(glb_out, cache=None)
  mid = int(scene.instances.material[0])
  tex_id = int(scene.materials.tex[mid, Slot.BASE_COLOR])
  img_id = int(scene.textures.image[tex_id])
  level0 = scene.images.level(img_id, 0)
  assert np.issubdtype(level0.dtype, np.floating)
  np.testing.assert_allclose(level0[..., 0], raw16 / 65535.0, atol=1e-3)

  # Data-URI through mujoco/from_gltf.py
  uri = "data:image/png;base64," + base64.b64encode(png16).decode("ascii")
  doc.images[0] = pygltflib.Image(uri=uri, mimeType="image/png")
  glb_uri = tmp_path / "i16_uri.glb"
  doc.save_binary(str(glb_uri))
  mjcf_dir = tmp_path / "mjcf"
  mj_from_gltf.convert(glb_uri, mjcf_dir, name="i16")
  saved_png = next((mjcf_dir / "textures").glob("*basecolor*.png"))
  with Image.open(saved_png) as out_im:
    got = np.asarray(out_im)[..., 0]
  np.testing.assert_array_equal(got, [[0, 64], [128, 255]])


def test_gltf_sparse_accessor_mat2_mat3_and_view_bounds(tmp_path: Path) -> None:
  """Sparse accessors scatter before normalization; MAT2/MAT3 work; bad view_bytes raises."""
  pygltflib = pytest.importorskip("pygltflib")

  base = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0], [7.0, 8.0, 9.0], [10.0, 11.0, 12.0]], dtype=np.float32)
  sparse_idx = np.array([1, 3], dtype=np.uint16)
  sparse_vals = np.array([[100.0, 200.0, 300.0], [400.0, 500.0, 600.0]], dtype=np.float32)
  # Normalized uint8 sparse onto bufferView-less zero base
  norm_idx = np.array([0, 2], dtype=np.uint8)
  norm_vals = np.array([[255, 0], [0, 255]], dtype=np.uint8)
  mat2 = np.array([[[1, 2], [3, 4]]], dtype=np.float32)
  mat3 = np.array([[[1, 2, 3], [4, 5, 6], [7, 8, 9]]], dtype=np.float32)

  blob = bytearray()
  views: list[pygltflib.BufferView] = []

  def push(arr: np.ndarray) -> int:
    blob.extend(b"\0" * (-len(blob) % 4))
    raw = arr.tobytes()
    views.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(raw)))
    blob.extend(raw)
    return len(views) - 1

  bv_base = push(base)
  bv_sidx = push(sparse_idx)
  bv_sval = push(sparse_vals)
  bv_nidx = push(norm_idx)
  bv_nval = push(norm_vals)
  bv_m2 = push(mat2)
  bv_m3 = push(mat3)
  # Out-of-bounds bufferView
  bv_oob = len(views)
  views.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob) - 2, byteLength=16))

  doc = pygltflib.GLTF2(
    buffers=[pygltflib.Buffer(byteLength=len(blob))],
    bufferViews=views,
    accessors=[
      pygltflib.Accessor(
        bufferView=bv_base,
        componentType=5126,
        count=4,
        type="VEC3",
        sparse=pygltflib.Sparse(
          count=2,
          indices=pygltflib.AccessorSparseIndices(bufferView=bv_sidx, componentType=5123),
          values=pygltflib.AccessorSparseValues(bufferView=bv_sval),
        ),
      ),
      pygltflib.Accessor(
        bufferView=None,
        componentType=5121,
        count=3,
        type="VEC2",
        normalized=True,
        sparse=pygltflib.Sparse(
          count=2,
          indices=pygltflib.AccessorSparseIndices(bufferView=bv_nidx, componentType=5121),
          values=pygltflib.AccessorSparseValues(bufferView=bv_nval),
        ),
      ),
      pygltflib.Accessor(bufferView=bv_m2, componentType=5126, count=1, type="MAT2"),
      pygltflib.Accessor(bufferView=bv_m3, componentType=5126, count=1, type="MAT3"),
    ],
  )
  doc.set_binary_blob(bytes(blob))
  p = tmp_path / "sparse.glb"
  doc.save_binary(str(p))

  g = Gltf(p)
  expected_base = base.copy()
  expected_base[[1, 3]] = sparse_vals
  np.testing.assert_allclose(g.accessor(0), expected_base)
  np.testing.assert_allclose(g.accessor(1), [[1.0, 0.0], [0.0, 0.0], [0.0, 1.0]], atol=1e-6)
  assert g.accessor(2).shape == (1, 4)
  assert g.accessor(3).shape == (1, 9)
  with pytest.raises(ValueError, match="out of bounds"):
    g.view_bytes(bv_oob)


def test_gltf_cyclic_nodes_and_uint32_index_overflow_raise_value_error(tmp_path: Path) -> None:
  """Cyclic node graphs and uint32 indices >= 2^31 raise ValueError."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)

  # Cyclic nodes: 0 -> 1 -> 0
  doc = pygltflib.GLTF2().load(str(src))
  doc.nodes = [pygltflib.Node(children=[1]), pygltflib.Node(children=[0])]
  doc.scenes = [pygltflib.Scene(nodes=[0])]
  cyclic = tmp_path / "cyclic.glb"
  doc.save_binary(str(cyclic))
  with pytest.raises(ValueError, match="cyclic node graph"):
    rw.formats.gltf.load(cyclic, cache=None)

  # uint32 index >= 2^31
  doc2 = pygltflib.GLTF2().load(str(src))
  blob = bytearray(doc2.binary_blob())
  blob += b"\0" * (-len(blob) % 4)
  huge_idx = np.array([0, 1, 1 << 31], dtype=np.uint32).tobytes()
  bv = len(doc2.bufferViews)
  doc2.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(huge_idx)))
  blob += huge_idx
  doc2.buffers[0].byteLength = len(blob)
  doc2.set_binary_blob(bytes(blob))
  acc = len(doc2.accessors)
  doc2.accessors.append(pygltflib.Accessor(bufferView=bv, componentType=5125, count=3, type="SCALAR"))
  doc2.meshes[0].primitives[0].indices = acc
  bad_idx = tmp_path / "huge_u32.glb"
  doc2.save_binary(str(bad_idx))
  with pytest.raises(ValueError, match=r"2\^31"):
    rw.formats.gltf.load(bad_idx, cache=None)


def test_gltf_ior_zero_sets_mirror_ior(tmp_path: Path) -> None:
  """KHR_materials_ior with ior == 0.0 sets specular_ior=1e6 (F0=1) with specular_weight=1."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  doc.materials[0].extensions = {"KHR_materials_ior": {"ior": 0.0}}
  out = tmp_path / "mirror.glb"
  doc.save_binary(str(out))

  scene = rw.formats.gltf.load(out, cache=None)
  mid = int(scene.instances.material[0])
  assert scene.materials.specular_ior[mid] == pytest.approx(1e6)
  assert scene.materials.specular_weight[mid] == pytest.approx(1.0)


def test_gltf_khr_specular_sets_dielectric_specular_level_on_metal(tmp_path: Path) -> None:
  """KHR_materials_specular sets DIELECTRIC_SPECULAR_LEVEL so specularFactor leaves metals lit."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  doc.materials[0].pbrMetallicRoughness.metallicFactor = 1.0
  doc.materials[0].extensions = {"KHR_materials_specular": {"specularFactor": 0.0}}
  out = tmp_path / "metal_spec.glb"
  doc.save_binary(str(out))

  scene = rw.formats.gltf.load(out, cache=None)
  mid = int(scene.instances.material[0])
  assert int(scene.materials.ext_flags[mid]) & int(MaterialFlags.DIELECTRIC_SPECULAR_LEVEL)
  assert scene.materials.base_metalness[mid] == pytest.approx(1.0)
  assert scene.materials.specular_weight[mid] == pytest.approx(0.0)


def test_gltf_spec_gloss_opacity_not_double_applied_and_wrap_preserved(tmp_path: Path) -> None:
  """SpecGloss with diffuseTexture absent and sg texture present does not square diffuseFactor[3],
  and preserves the reference sampler's wrap modes."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  # Sampler 0: CLAMP_TO_EDGE (33071) on S, MIRRORED_REPEAT (33648) on T.
  doc.samplers = [pygltflib.Sampler(wrapS=33071, wrapT=33648)]
  doc.textures[0].sampler = 0
  doc.materials[0].alphaMode = "BLEND"
  doc.materials[0].extensions = {
    "KHR_materials_pbrSpecularGlossiness": {
      "diffuseFactor": [0.8, 0.4, 0.2, 0.5],
      "specularFactor": [0.2, 0.2, 0.2],
      "glossinessFactor": 0.8,
      "specularGlossinessTexture": {"index": 0},
    }
  }
  out = tmp_path / "sg.glb"
  doc.save_binary(str(out))

  scene = rw.formats.gltf.load(out, cache=None)
  mid = int(scene.instances.material[0])
  assert int(scene.materials.ext_alpha_mode[mid]) == int(AlphaMode.BLEND)
  # Alpha 0.5 was baked into base_rgba[..., 3], so scalar geometry_opacity must be reset to 1.0.
  assert scene.materials.geometry_opacity[mid] == pytest.approx(1.0)
  op_tex = int(scene.materials.tex[mid, Slot.GEOMETRY_OPACITY])
  assert op_tex >= 0
  base_tex = int(scene.materials.tex[mid, Slot.BASE_COLOR])
  assert int(scene.textures.wrap[base_tex, 0]) == int(Wrap.CLAMP)
  assert int(scene.textures.wrap[base_tex, 1]) == int(Wrap.MIRROR)
  img_id = int(scene.textures.image[op_tex])
  alpha_u8 = scene.images.level(img_id)[..., 3]
  assert int(alpha_u8[0, 0]) in (127, 128)


def test_gltf_msft_dds_missing_source_does_not_grab_last_image(tmp_path: Path) -> None:
  """MSFT_texture_dds without a valid 'source' does not index images[-1]."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  # Image 0 points to a missing external PNG; image 1 is a valid embedded PNG.
  doc.images[0] = pygltflib.Image(uri="missing.png")
  doc.textures[0].extensions = {"MSFT_texture_dds": {}}  # missing "source"
  out = tmp_path / "dds_missing.glb"
  doc.save_binary(str(out))

  with pytest.raises(FileNotFoundError, match=r"missing\.png"):
    rw.formats.gltf.load(out, cache=None)
  scene = rw.formats.gltf.load(out, cache=None, options=rw.SceneOptions(missing_files="report"))
  assert list(scene.report.missing) == [str(tmp_path / "missing.png")]


def test_gltf_bufferviewless_accessor_returns_zeros(tmp_path: Path) -> None:
  """BufferView-less accessors return all-zeros arrays per glTF 2.0 §3.6.2.1."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  from raywarp.formats.gltf.reader import Gltf

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  doc.accessors.append(pygltflib.Accessor(bufferView=None, componentType=5126, count=5, type="VEC3"))
  doc.accessors.append(pygltflib.Accessor(bufferView=None, componentType=5121, count=4, type="SCALAR", normalized=True))
  out = tmp_path / "zeros.glb"
  doc.save_binary(str(out))

  g = Gltf(out)
  v = g.accessor(len(doc.accessors) - 2)
  assert v.shape == (5, 3) and v.dtype == np.float32
  np.testing.assert_array_equal(v, 0.0)
  s = g.accessor(len(doc.accessors) - 1)
  assert s.shape == (4,) and s.dtype == np.float32
  np.testing.assert_array_equal(s, 0.0)


def test_gltf_camera_zero_yfov_light_range_and_nan_normals(tmp_path: Path) -> None:
  """Perspective camera with yfov <= 0 is dropped cleanly, a punctual light's range ignores its
  node's scale (KHR_lights_punctual), and non-finite normals are dropped via finite_attributes."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  src = tmp_path / "quad.glb"
  quad_glb(src)
  doc = pygltflib.GLTF2().load(str(src))
  # Add NaN normals to mesh 0 primitive 0.
  blob = bytearray(doc.binary_blob())
  blob += b"\0" * (-len(blob) % 4)
  bad_normals = np.array([[0, 0, 1], [np.nan, 0, 1], [0, 0, 1], [0, 0, 1]], np.float32).tobytes()
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(bad_normals)))
  doc.accessors.append(pygltflib.Accessor(bufferView=len(doc.bufferViews) - 1, componentType=5126, count=4, type="VEC3"))
  doc.meshes[0].primitives[0].attributes.NORMAL = len(doc.accessors) - 1
  blob += bad_normals
  doc.buffers[0].byteLength = len(blob)
  doc.set_binary_blob(bytes(blob))
  # Add camera with yfov=0 and a scaled point light with range=4.0.
  doc.cameras = [pygltflib.Camera(type="perspective", perspective=pygltflib.Perspective(yfov=0.0, znear=0.1))]
  doc.extensions = {"KHR_lights_punctual": {"lights": [{"type": "point", "intensity": 10.0, "range": 4.0}]}}
  doc.nodes.append(
    pygltflib.Node(
      name="cam_and_light",
      scale=[2.0, 2.0, 2.0],
      camera=0,
      extensions={"KHR_lights_punctual": {"light": 0}},
    )
  )
  doc.scenes[0].nodes.append(len(doc.nodes) - 1)
  out = tmp_path / "hardened.glb"
  doc.save_binary(str(out))

  scene = rw.formats.gltf.load(out, cache=None)
  assert len(scene.cameras) == 0
  assert "camera.invalid" in scene.report.dropped
  assert "gltf.mesh.normals.non_finite" in scene.report.dropped
  assert len(scene.lights) == 1
  assert scene.lights.ext_range[0] == pytest.approx(4.0)


def test_gltf_texture_source_priority_and_dds_fallback(tmp_path: Path) -> None:
  """`texture_source` picks `EXT_texture_webp` first, then an existing `texture.source`, and falls
  back to `MSFT_texture_dds` when `texture.source` is missing on disk (Niagara Bistro)."""
  (tmp_path / "real.png").write_bytes(_png_bytes((200, 100, 50, 255)))
  (tmp_path / "alt.dds").write_bytes(b"DDS ")
  (tmp_path / "hi.webp").write_bytes(_png_bytes((50, 100, 200, 255)))
  doc_path = _minimal_gltf(
    tmp_path,
    extra={
      "images": [{"uri": "real.png"}, {"uri": "missing.png"}, {"uri": "alt.dds"}, {"uri": "hi.webp"}],
      "textures": [
        # Existing PNG + DDS extension -> valid source (0) wins over DDS (2).
        {"source": 0, "extensions": {"MSFT_texture_dds": {"source": 2}}},
        # Missing PNG + DDS extension (Niagara Bistro pattern) -> DDS fallback (2) wins.
        {"source": 1, "extensions": {"MSFT_texture_dds": {"source": 2}}},
        # WebP extension + existing PNG -> WebP (3) wins.
        {"source": 0, "extensions": {"EXT_texture_webp": {"source": 3}}},
      ],
      "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
    },
  )
  g = Gltf(doc_path)
  assert g.texture_source(0) == 0
  assert g.texture_source(1) == 2
  assert g.texture_source(2) == 3


def test_gltf_sheen_roughness_texture_is_squared(tmp_path: Path) -> None:
  """`KHR_materials_sheen.sheenRoughnessTexture` alpha is squared to Charlie roughness `alpha`."""
  # Alpha = 128 (~0.502) -> squared ~ 0.252 -> ~64 uint8.
  png_b64 = base64.b64encode(_png_bytes((0, 0, 0, 128))).decode("ascii")
  doc_path = _minimal_gltf(
    tmp_path,
    extra={
      "images": [{"uri": f"data:image/png;base64,{png_b64}"}],
      "textures": [{"source": 0}],
      "materials": [
        {
          "extensions": {
            "KHR_materials_sheen": {
              "sheenColorFactor": [0.8, 0.8, 0.8],
              "sheenRoughnessFactor": 1.0,
              "sheenRoughnessTexture": {"index": 0},
            }
          }
        }
      ],
    },
  )
  scene = load_gltf(doc_path)
  assert len(scene.textures) == 1
  img0 = scene.images.level(int(scene.textures.image[0]), 0)
  val = int(img0[0, 0, 0])
  assert 60 <= val <= 68, f"expected squared sheen roughness ~64, got {val}"


def test_gltf_corrupt_image_raises_or_is_reported(tmp_path: Path) -> None:
  """Corrupt embedded image bytes raise, naming the image, or are reported when asked to."""
  bad_b64 = base64.b64encode(b"not-a-valid-image").decode("ascii")
  doc_path = _minimal_gltf(
    tmp_path,
    extra={
      "images": [{"uri": f"data:image/png;base64,{bad_b64}"}],
      "textures": [{"source": 0}],
      "materials": [{"pbrMetallicRoughness": {"baseColorTexture": {"index": 0}}}],
    },
  )
  with pytest.raises(ValueError, match=rf"{re.escape(str(doc_path))} \(image 0\)"):
    load_gltf(doc_path)
  scene = load_gltf(doc_path, options=rw.SceneOptions(missing_files="report"))
  assert "gltf.image.decode_failed" in scene.report.dropped and len(scene.report.unreadable) == 1


def test_gltf_mesh_validates_indices_and_attribute_lengths(tmp_path: Path) -> None:
  """`_build_mesh` rejects out-of-range vertex indices and mismatched attribute lengths."""
  # Out-of-range index 99 for 3-vertex mesh.
  verts = np.array([[0.0, 0.0, 0.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)
  bad_idx = np.array([0, 1, 99], dtype=np.uint16)
  raw = verts.tobytes() + bad_idx.tobytes()
  b64 = base64.b64encode(raw).decode("ascii")
  p_oob = tmp_path / "oob.gltf"
  p_oob.write_text(
    json.dumps(
      {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": f"data:application/octet-stream;base64,{b64}", "byteLength": len(raw)}],
        "bufferViews": [
          {"buffer": 0, "byteOffset": 0, "byteLength": verts.nbytes},
          {"buffer": 0, "byteOffset": verts.nbytes, "byteLength": bad_idx.nbytes},
        ],
        "accessors": [
          {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
          {"bufferView": 1, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0}, "indices": 1}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
      }
    )
  )
  with pytest.raises(ValueError, match="out of range"):
    load_gltf(p_oob)

  # Mismatched NORMAL count (2 != 3).
  bad_nrm = np.array([[0.0, 0.0, 1.0], [0.0, 0.0, 1.0]], dtype=np.float32)
  ok_idx = np.array([0, 1, 2], dtype=np.uint16)
  raw2 = verts.tobytes() + bad_nrm.tobytes() + ok_idx.tobytes()
  b64_2 = base64.b64encode(raw2).decode("ascii")
  p_len = tmp_path / "bad_nrm.gltf"
  p_len.write_text(
    json.dumps(
      {
        "asset": {"version": "2.0"},
        "buffers": [{"uri": f"data:application/octet-stream;base64,{b64_2}", "byteLength": len(raw2)}],
        "bufferViews": [
          {"buffer": 0, "byteOffset": 0, "byteLength": verts.nbytes},
          {"buffer": 0, "byteOffset": verts.nbytes, "byteLength": bad_nrm.nbytes},
          {"buffer": 0, "byteOffset": verts.nbytes + bad_nrm.nbytes, "byteLength": ok_idx.nbytes},
        ],
        "accessors": [
          {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3"},
          {"bufferView": 1, "componentType": 5126, "count": 2, "type": "VEC3"},
          {"bufferView": 2, "componentType": 5123, "count": 3, "type": "SCALAR"},
        ],
        "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "NORMAL": 1}, "indices": 2}]}],
        "nodes": [{"mesh": 0}],
        "scenes": [{"nodes": [0]}],
        "scene": 0,
      }
    )
  )
  with pytest.raises(ValueError, match="NORMAL count"):
    load_gltf(p_len)


def test_gltf_supported_extensions_and_squared_sheen_roughness(tmp_path: Path) -> None:
  """Implemented KHR_materials_* extensions are supported and sheenRoughnessFactor is squared."""
  pygltflib = pytest.importorskip("pygltflib")
  from fixtures.gltf import quad_glb

  from raywarp.formats.gltf.reader import SUPPORTED_EXTENSIONS

  for ext in ("KHR_materials_volume", "KHR_materials_specular", "KHR_materials_sheen", "KHR_materials_anisotropy"):
    assert ext in SUPPORTED_EXTENSIONS

  base = tmp_path / "quad.glb"
  quad_glb(base)
  doc = pygltflib.GLTF2().load(str(base))
  doc.extensionsRequired = [
    "KHR_materials_volume",
    "KHR_materials_specular",
    "KHR_materials_sheen",
    "KHR_materials_anisotropy",
  ]
  doc.materials[0].extensions = {
    "KHR_materials_sheen": {"sheenColorFactor": [0.5, 0.5, 0.5], "sheenRoughnessFactor": 0.5},
  }
  out = tmp_path / "req_mats.glb"
  doc.save_binary(str(out))

  scene = rw.formats.gltf.load(out, cache=None)
  ex_idx = int(scene.materials.extras[int(scene.instances.material[0])])
  assert scene.material_extras.fuzz_roughness[ex_idx] == pytest.approx(0.25)


def test_gltf_iridescence_reader_bounds(tmp_path: Path) -> None:
  # 1. KHR_materials_iridescence -> OpenPBR thin_film_* (nm -> um) + reader bounds check.
  gltf_path = tmp_path / "irid.gltf"
  buf_path = tmp_path / "mesh.bin"
  pts = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=np.float32)
  tans = np.array([[1, 0, 0, 1], [1, 0, 0, 1], [1, 0, 0, 1]], dtype=np.float32)
  buf_path.write_bytes(pts.tobytes() + tans.tobytes())
  doc = {
    "asset": {"version": "2.0"},
    "buffers": [{"uri": "mesh.bin", "byteLength": pts.nbytes + tans.nbytes}],
    "bufferViews": [
      {"buffer": 0, "byteOffset": 0, "byteLength": pts.nbytes},
      {"buffer": 0, "byteOffset": pts.nbytes, "byteLength": tans.nbytes},
    ],
    "accessors": [
      {"bufferView": 0, "componentType": 5126, "count": 3, "type": "VEC3", "min": [0, 0, 0], "max": [1, 1, 0]},
      {"bufferView": 1, "componentType": 5126, "count": 3, "type": "VEC4"},
    ],
    "materials": [
      {
        "name": "Soap",
        "extensions": {
          "KHR_materials_iridescence": {
            "iridescenceFactor": 0.75,
            "iridescenceIor": 1.6,
            "iridescenceThicknessMaximum": 500.0,
          }
        },
      }
    ],
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "TANGENT": 1}, "material": 0}]}],
    "nodes": [{"mesh": 0}],
    "scenes": [{"nodes": [0]}],
    "scene": 0,
  }
  gltf_path.write_text(json.dumps(doc), encoding="utf-8")
  builder = gltf_to_scene.read(gltf_path)
  sc = builder.build()
  assert float(sc.material_extras.thin_film_weight[0]) == pytest.approx(0.75, abs=1e-5)
  assert float(sc.material_extras.thin_film_ior[0]) == pytest.approx(1.6, abs=1e-5)
  assert float(sc.material_extras.thin_film_thickness[0]) == pytest.approx(0.5, abs=1e-5)

  # reader.decode_images raises ValueError (never raw IndexError) on out-of-range image index.
  g = gltf_reader.Gltf(gltf_path)
  with pytest.raises(ValueError, match="out of range"):
    g.decode_images([99])

  # A file without scenes is empty.
  empty_gltf = tmp_path / "empty.gltf"
  empty_gltf.write_text(json.dumps({"asset": {"version": "2.0"}, "scenes": []}), encoding="utf-8")
  assert gltf_to_scene.read(empty_gltf).build().ninstance == 0


def test_gltf_iridescence_supported_and_specgloss_3elem_diffuse(tmp_path: Path) -> None:
  pytest.importorskip("pygltflib")
  doc = _minimal_gltf_dict()
  doc["extensionsUsed"] = ["KHR_materials_iridescence", "KHR_materials_pbrSpecularGlossiness"]
  doc["extensionsRequired"] = ["KHR_materials_iridescence"]
  materials = doc["materials"]
  assert isinstance(materials, list)
  mat0 = materials[0]
  assert isinstance(mat0, dict)
  mat0["extensions"] = {
    "KHR_materials_iridescence": {"iridescenceFactor": 0.7, "iridescenceIor": 1.4, "iridescenceThicknessMaximum": 350.0},
    "KHR_materials_pbrSpecularGlossiness": {"diffuseFactor": [0.8, 0.2, 0.1], "specularFactor": [0.04, 0.04, 0.04]},
  }
  mat0["alphaMode"] = "BLEND"
  path = tmp_path / "irid_sg.gltf"
  path.write_text(json.dumps(doc))

  builder = gltf_to_scene.read(path)
  mat = builder.materials[0]
  assert mat.geometry_opacity == pytest.approx(1.0)
  assert mat.extras is not None
  assert mat.extras.thin_film_weight == pytest.approx(0.7)
  assert mat.extras.thin_film_ior == pytest.approx(1.4)
  assert mat.extras.thin_film_thickness == pytest.approx(0.35)


@pytest.mark.parametrize(
  ("patch_fn", "match"),
  [
    (lambda d: d["scenes"][0].__setitem__("nodes", [99]), "node index 99"),
    (lambda d: d["nodes"][0].__setitem__("mesh", 42), "mesh index 42"),
    (lambda d: d["meshes"][0]["primitives"][0].__setitem__("material", 7), "material index 7"),
    (lambda d: d["nodes"][0].__setitem__("camera", 3), "camera index 3"),
    (lambda d: d.__setitem__("scene", 5), "scene index 5"),
  ],
)
def test_gltf_out_of_range_indices_raise_value_error(
  tmp_path: Path, patch_fn: Callable[[dict[str, object]], object], match: str
) -> None:
  pytest.importorskip("pygltflib")
  doc = _minimal_gltf_dict()
  patch_fn(doc)
  path = tmp_path / "bad.gltf"
  path.write_text(json.dumps(doc))
  with pytest.raises(ValueError, match=match):
    gltf_to_scene.read(path)


def test_gltf_reports_dropped_skin_and_morph_targets(tmp_path: Path) -> None:
  pytest.importorskip("pygltflib")
  doc = _minimal_gltf_dict()
  nodes = doc["nodes"]
  meshes = doc["meshes"]
  assert isinstance(nodes, list) and isinstance(nodes[0], dict)
  assert isinstance(meshes, list) and isinstance(meshes[0], dict)
  prims = meshes[0]["primitives"]
  assert isinstance(prims, list) and isinstance(prims[0], dict)
  nodes[0]["skin"] = 0
  prims[0]["targets"] = [{"POSITION": 0}]
  path = tmp_path / "rigged.gltf"
  path.write_text(json.dumps(doc))
  builder = gltf_to_scene.read(path)
  assert builder.report.dropped["gltf.node.skin"] == 1
  assert builder.report.dropped["gltf.primitive.morph_targets"] == 1


def test_gltf_reports_failed_spec_gloss_sheen_and_unsupported_optional_extensions(tmp_path: Path) -> None:
  doc = _minimal_gltf_dict()
  doc["extensionsUsed"] = [
    "KHR_materials_pbrSpecularGlossiness",
    "KHR_materials_sheen",
    "KHR_materials_dispersion",
    "KHR_materials_diffuse_transmission",
    "EXT_mesh_gpu_instancing",
  ]
  doc["images"] = [{"uri": "missing_external_tex.png"}]
  doc["textures"] = [{"source": 0}]
  materials = doc["materials"]
  assert isinstance(materials, list) and isinstance(materials[0], dict)
  materials[0]["extensions"] = {
    "KHR_materials_pbrSpecularGlossiness": {"diffuseTexture": {"index": 0}},
    "KHR_materials_sheen": {
      "sheenColorFactor": [1.0, 1.0, 1.0],
      "sheenRoughnessFactor": 0.5,
      "sheenRoughnessTexture": {"index": 0},
    },
    "KHR_materials_dispersion": {"dispersion": 0.4},
    "KHR_materials_diffuse_transmission": {"diffuseTransmissionFactor": 0.5},
  }
  nodes = doc["nodes"]
  assert isinstance(nodes, list) and isinstance(nodes[0], dict)
  nodes[0]["extensions"] = {"EXT_mesh_gpu_instancing": {"attributes": {}}}
  path = tmp_path / "drops.gltf"
  path.write_text(json.dumps(doc), encoding="utf-8")

  builder = gltf_to_scene.read(path)
  dropped = builder.report.dropped
  assert dropped["gltf.KHR_materials_pbrSpecularGlossiness.bake_failed"] == 1
  assert dropped["gltf.KHR_materials_sheen.sheenRoughnessTexture"] == 1
  assert dropped["gltf.extension.unsupported:KHR_materials_dispersion"] == 1
  assert dropped["gltf.extension.unsupported:KHR_materials_diffuse_transmission"] == 1
  assert dropped["gltf.extension.unsupported:EXT_mesh_gpu_instancing"] == 1
  assert dropped["gltf.material.extension.unsupported:KHR_materials_dispersion"] == 1
  assert dropped["gltf.material.extension.unsupported:KHR_materials_diffuse_transmission"] == 1
  assert dropped["gltf.node.extension.unsupported:EXT_mesh_gpu_instancing"] == 1
