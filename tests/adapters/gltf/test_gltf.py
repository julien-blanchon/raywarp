"""rw.formats.gltf: glTF files read into scenes, and the scene cache."""

from __future__ import annotations

import base64
import json
import struct

import numpy as np
import pytest

pygltflib = pytest.importorskip("pygltflib", reason="needs pygltflib")
from fixtures.gltf import quad_glb

import raywarp as rw
import raywarp.formats.gltf
from raywarp import cli
from raywarp.formats.gltf import to_scene


def _with_colors(src, dst, colors: np.ndarray) -> None:
  doc = pygltflib.GLTF2().load(str(src))
  blob = doc.binary_blob()
  blob += b"\0" * (-len(blob) % 4)
  data = colors.astype(np.float32).tobytes()
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(data)))
  doc.accessors.append(pygltflib.Accessor(bufferView=len(doc.bufferViews) - 1, componentType=5126, count=4, type="VEC4"))
  doc.meshes[0].primitives[0].attributes.COLOR_0 = len(doc.accessors) - 1
  doc.buffers[0].byteLength = len(blob) + len(data)
  doc.set_binary_blob(blob + data)
  doc.save_binary(str(dst))


def test_color_0_multiplies_the_base_color(tmp_path):
  quad_glb(tmp_path / "quad.glb")
  colors = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 0.5]], np.float32)
  _with_colors(tmp_path / "quad.glb", tmp_path / "c.glb", colors)
  s = rw.formats.gltf.load(tmp_path / "c.glb", cache=None)
  mid = int(s.instances.material[0])
  assert s.materials.ext_flags[mid] & rw.scene.MaterialFlags.VERTEX_COLOR
  assert s.materials.tex[mid, rw.scene.Slot.BASE_COLOR] >= 0  # textured and vertex colored
  m = s.meshes.get(int(s.instances.mesh[0]))
  got = m.colors[m.color_idx].reshape(-1, 4)
  assert {tuple(c) for c in got.tolist()} == {tuple(c) for c in colors.tolist()}  # every vertex's own color


def _write(path, nodes: list[dict], **parts) -> None:
  """A glTF file with one mesh, a red triangle without a material, and these `nodes`."""
  points = np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], np.float32).tobytes()
  data = points + np.array([[1, 0, 0]] * 3, np.float32).tobytes()
  doc = {
    "asset": {"version": "2.0"},
    "scenes": [{"nodes": list(range(len(nodes)))}],
    "nodes": nodes,
    "meshes": [{"primitives": [{"attributes": {"POSITION": 0, "COLOR_0": 1}}]}],
    "accessors": [{"bufferView": i, "componentType": 5126, "count": 3, "type": "VEC3"} for i in range(2)],
    "bufferViews": [{"buffer": 0, "byteOffset": 36 * i, "byteLength": 36} for i in range(2)],
    "buffers": [{"byteLength": 72, "uri": "data:;base64," + base64.b64encode(data).decode()}],
  }
  path.write_text(json.dumps(doc | parts))


def test_a_mesh_without_a_material_has_the_default_one_and_its_vertex_colors(tmp_path):
  _write(tmp_path / "a.gltf", [{"mesh": 0}])
  s = rw.formats.gltf.load(tmp_path / "a.gltf", cache=None)
  k = int(s.instances.material[0])
  assert k >= 0, "the vertex colors are a material's"
  assert s.materials.ext_flags[k] & rw.scene.MaterialFlags.VERTEX_COLOR
  assert s.materials.base_color[k].tolist() == [1.0, 1.0, 1.0]
  assert (s.materials.base_metalness[k], s.materials.specular_roughness[k]) == (1.0, 1.0)


def test_the_scale_of_a_node_changes_no_camera_or_light(tmp_path):
  """glTF 2.0 3.10.2 and KHR_lights_punctual: a model in centimetres has nodes scaled by 0.01."""
  small = {"scale": [0.01] * 3}
  ortho = {"xmag": 5.0, "ymag": 4.0, "znear": 0.1, "zfar": 100.0}
  _write(
    tmp_path / "a.gltf",
    [small | {"camera": 0}, small | {"extensions": {"KHR_lights_punctual": {"light": 0}}}],
    cameras=[{"type": "orthographic", "orthographic": ortho}],
    extensions={"KHR_lights_punctual": {"lights": [{"type": "point", "range": 10.0}]}},
  )
  s = rw.formats.gltf.load(tmp_path / "a.gltf", cache=None)
  got = [float(getattr(s.cameras, c)[0]) for c in ("horizontal_aperture", "vertical_aperture", "near", "far")]
  np.testing.assert_allclose(got, [10.0, 8.0, 0.1, 100.0], rtol=1e-6)
  assert float(s.lights.ext_range[0]) == 10.0


def test_an_edited_asset_is_read_again(tmp_path, monkeypatch):
  """An unchanged asset maps its cached scene without a read; an edited one is read again."""
  quad_glb(tmp_path / "quad.glb")
  cache = tmp_path / "cache"
  first = rw.formats.gltf.load(tmp_path / "quad.glb", cache=cache)
  assert first.ninstance == 1 and first.materials.tex[int(first.instances.material[0]), rw.scene.Slot.BASE_COLOR] >= 0
  assert list(cache.glob("*.rayw"))
  with monkeypatch.context() as patch:
    patch.setattr(to_scene, "read", lambda *_, **__: pytest.fail("read an unchanged asset"))
    rw.formats.gltf.load(tmp_path / "quad.glb", cache=cache)
  quad_glb(tmp_path / "quad.glb", scale=(2.0, 1.0, 1.0))
  second = rw.formats.gltf.load(tmp_path / "quad.glb", cache=cache)
  assert not np.array_equal(first.instances.xform, second.instances.xform)


def test_loading_writes_nothing_beside_the_asset(tmp_path):
  quad_glb(tmp_path / "quad.glb")
  gpu = raywarp.formats.gltf.scene(tmp_path / "quad.glb", device="cpu")
  assert gpu.ninstance == 1
  assert sorted(p.name for p in tmp_path.iterdir()) == ["quad.glb"]


def _with_accessor(src, dst, data: bytes, **accessor) -> int:
  """`src` with one more buffer view of `data` and an accessor over it, saved as `dst`; returns
  the accessor's index."""
  doc = pygltflib.GLTF2().load(str(src))
  blob = doc.binary_blob()
  blob += b"\0" * (-len(blob) % 4)
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(data)))
  doc.accessors.append(pygltflib.Accessor(bufferView=len(doc.bufferViews) - 1, **accessor))
  doc.buffers[0].byteLength = len(blob) + len(data)
  doc.set_binary_blob(blob + data)
  doc.save_binary(str(dst))
  return len(doc.accessors) - 1


def test_signed_normalized_accessors_read_in_minus_one_to_one(tmp_path):
  """glTF 2.0 §3.11: a normalized signed component c reads max(c / 127, -1): -128 is -1."""
  from raywarp.formats.gltf.reader import Gltf

  quad_glb(tmp_path / "quad.glb")
  data = np.array([-128, -127, 0, 127], np.int8).tobytes()
  i = _with_accessor(
    tmp_path / "quad.glb", tmp_path / "n.glb", data, componentType=5120, count=4, type="SCALAR", normalized=True
  )
  got = Gltf(tmp_path / "n.glb").accessor(i)
  np.testing.assert_allclose(got, [-1.0, -1.0, 0.0, 1.0])


def test_an_accessor_overrunning_its_buffer_view_raises(tmp_path):
  """Elements past the view's bytes are an error, not a read of whatever memory follows."""
  from raywarp.formats.gltf.reader import Gltf

  quad_glb(tmp_path / "quad.glb")
  data = np.zeros(4, np.float32).tobytes()  # 1 VEC4, the accessor claims 1000
  i = _with_accessor(tmp_path / "quad.glb", tmp_path / "bad.glb", data, componentType=5126, count=1000, type="VEC4")
  with pytest.raises(ValueError, match="overruns its buffer view"):
    Gltf(tmp_path / "bad.glb").accessor(i)


def test_punctual_lights_keep_their_candela_and_lux(tmp_path):
  """KHR_lights_punctual: a point / spot light's intensity is its candela (also under a scaled
  node), a directional light's its lux (the normalized sphere gave a quarter of the candela)."""
  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc.extensionsUsed = [*(doc.extensionsUsed or []), "KHR_lights_punctual"]
  spot = {"type": "spot", "intensity": 100.0, "spot": {"innerConeAngle": 0.3, "outerConeAngle": 0.6}}
  doc.extensions = {
    "KHR_lights_punctual": {"lights": [{"type": "point", "intensity": 100.0}, spot, {"type": "directional", "intensity": 5.0}]}
  }
  for k, scale in enumerate((1.0, 3.0, 1.0)):
    node = pygltflib.Node(translation=[0.0, 0.0, 2.0], scale=[scale] * 3, extensions={"KHR_lights_punctual": {"light": k}})
    doc.nodes.append(node)
    doc.scenes[0].nodes.append(len(doc.nodes) - 1)
  doc.save_binary(str(tmp_path / "lit.glb"))
  from raywarp.scene.lighting.derive import derive_lights

  derived = derive_lights(rw.formats.gltf.load(tmp_path / "lit.glb").lights)
  np.testing.assert_allclose(np.asarray(derived.intensity)[:, 0], [100.0, 100.0, 5.0], rtol=1e-5)


def test_occlusion_strength_scales_the_occlusion(tmp_path):
  """glTF's occlusionTexture.strength s: occlusion 1 + s (ao - 1) (it was ignored: s = 1)."""
  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc.materials[0].occlusionTexture.strength = 0.25
  doc.save_binary(str(tmp_path / "ao.glb"))
  m = rw.formats.gltf.load(tmp_path / "ao.glb").materials
  slot = rw.scene.Slot.OCCLUSION
  assert m.tex[0, slot] >= 0
  np.testing.assert_allclose(m.tex_scale[0, slot][:3], 0.25)
  np.testing.assert_allclose(m.tex_bias[0, slot][:3], 0.75)


def test_verify_is_usd_loads(tmp_path, monkeypatch):
  """`gltf.load(verify=)` is `rw.formats.usd.load`'s ("source": the cached scene is fresh by the
  source file alone; "files": by every file); an unknown value raises before any read."""
  import raywarp.formats.gltf

  quad_glb(tmp_path / "quad.glb")
  cache = tmp_path / "cache"
  first = raywarp.formats.gltf.load(tmp_path / "quad.glb", cache=cache, verify="source")
  assert (
    raywarp.formats.gltf.load(tmp_path / "quad.glb", cache=cache, verify="source").report.timings.get("warm_load") is not None
  )
  assert raywarp.formats.gltf.load(tmp_path / "quad.glb", cache=cache).ninstance == first.ninstance
  monkeypatch.setattr(to_scene, "read", lambda *_, **__: pytest.fail("read before checking verify"))
  with pytest.raises(ValueError, match="verify must be one of"):
    raywarp.formats.gltf.load(tmp_path / "other.glb", verify="nope")  # pyrefly: ignore[bad-argument-type]


def test_khr_materials_unlit_sets_the_unlit_flag(tmp_path):
  """KHR_materials_unlit sets `MaterialFlags.UNLIT` (rendered display-relative); a lit material
  has none."""
  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc.materials[0].extensions = {"KHR_materials_unlit": {}}
  doc.extensionsUsed = [*(doc.extensionsUsed or []), "KHR_materials_unlit"]
  doc.save_binary(str(tmp_path / "unlit.glb"))
  for name, unlit in (("quad", False), ("unlit", True)):
    s = rw.formats.gltf.load(tmp_path / f"{name}.glb", cache=None)
    flags = int(s.materials.ext_flags[int(s.instances.material[0])])
    assert bool(flags & rw.scene.MaterialFlags.UNLIT) == unlit, name


def test_emissive_factor_is_display_relative(tmp_path):
  """glTF's `emissiveFactor` is display-referred: the material has `MaterialFlags.DISPLAY_EMISSION`
  (its emission shown display-relative, the surface lit); one without emission has none."""
  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc.materials[0].emissiveFactor = [1.0, 0.5, 0.0]
  doc.save_binary(str(tmp_path / "emissive.glb"))
  for name, display in (("quad", False), ("emissive", True)):
    s = rw.formats.gltf.load(tmp_path / f"{name}.glb", cache=None)
    flags = int(s.materials.ext_flags[int(s.instances.material[0])])
    assert bool(flags & rw.scene.MaterialFlags.DISPLAY_EMISSION) == display, name
    assert not flags & rw.scene.MaterialFlags.UNLIT, name


def test_emission_follows_an_absolute_environment(tmp_path):
  """Emission is in the environment's units: x k nits under `envmap_intensity=k`, else display-
  relative."""
  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc.materials[0].emissiveFactor = [1.0, 0.5, 0.0]
  doc.save_binary(str(tmp_path / "emissive.glb"))
  sky = np.full((8, 16, 3), 0.5, np.float32)
  display = rw.scene.MaterialFlags.DISPLAY_EMISSION
  for lighting, scale, flagged in (
    (rw.Lighting(envmap=sky, envmap_intensity=3.0), 3.0, False),
    (rw.Lighting(envmap=sky, envmap_intensity=3.0, replace=True), 3.0, False),
    (rw.Lighting(envmap=sky), 1.0, True),
    (rw.Lighting(ambient=(0.1, 0.1, 0.1)), 1.0, True),
  ):
    s = rw.formats.gltf.load(tmp_path / "emissive.glb", lighting=lighting, cache=None)
    m = int(s.instances.material[0])
    assert bool(int(s.materials.ext_flags[m]) & display) == flagged, lighting
    np.testing.assert_allclose(s.materials.emission()[m], np.array([1.0, 0.5, 0.0]) * scale, rtol=1e-6)


def test_uri_path_blocks_traversal_and_absolute_paths(tmp_path):
  """`Gltf.uri_path` rejects `..` traversal, percent-encoded traversal, absolute paths, schemes
  and symlinks escaping the asset root directory."""
  from raywarp.formats.gltf.reader import Gltf

  asset_dir = tmp_path / "asset"
  asset_dir.mkdir()
  quad_glb(asset_dir / "quad.glb")
  secret = tmp_path / "secret.bin"
  secret.write_bytes(b"secret")
  escape_link = asset_dir / "escape.bin"
  escape_link.symlink_to(secret)
  inside = asset_dir / "sub" / "ok.bin"
  inside.parent.mkdir()
  inside.write_bytes(b"ok")

  gltf = Gltf(asset_dir / "quad.glb")
  assert gltf.uri_path("sub/ok.bin") == inside.resolve()
  assert gltf.uri_path("data:application/octet-stream;base64,AA==") is None
  for bad in (
    "../secret.bin",
    "%2e%2e/secret.bin",
    "sub/../../secret.bin",
    str(secret),
    "/etc/passwd",
    "file:///etc/passwd",
    "http://evil.example/a.bin",
    "escape.bin",
    "bad\x00name.bin",
  ):
    with pytest.raises(ValueError):
      gltf.uri_path(bad)


def test_unsupported_required_extensions_and_ktx2_raise_clear_errors(tmp_path):
  """Unsupported `extensionsRequired` and sourceless KTX2/BasisU textures raise clear ValueErrors
  naming the extension."""
  from raywarp.formats.gltf.reader import Gltf

  quad_glb(tmp_path / "quad.glb")
  for ext in ("KHR_draco_mesh_compression", "KHR_texture_basisu"):
    doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
    doc.extensionsRequired = [ext]
    out = tmp_path / f"req_{ext}.glb"
    doc.save_binary(str(out))
    with pytest.raises(ValueError, match=ext):
      Gltf(out)

  # Sourceless KTX2/BasisU texture without extensionsRequired still fails with the extension name.
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc.textures[0].source = None
  doc.textures[0].extensions = {"KHR_texture_basisu": {"source": 0}}
  out = tmp_path / "tex_KHR_texture_basisu.glb"
  doc.save_binary(str(out))
  with pytest.raises(ValueError, match="KHR_texture_basisu"):
    rw.formats.gltf.load(out, cache=None)


def test_color_0_does_not_mutate_shared_material(tmp_path):
  """Two primitives sharing one glTF material — one with COLOR_0 and one without — get distinct
  materials so VERTEX_COLOR is not leaked onto the uncolored primitive."""
  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  blob = doc.binary_blob()
  blob += b"\0" * (-len(blob) % 4)
  colors = np.array([[1, 0, 0, 1], [0, 1, 0, 1], [0, 0, 1, 1], [1, 1, 1, 1]], np.float32).tobytes()
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(colors)))
  doc.accessors.append(pygltflib.Accessor(bufferView=len(doc.bufferViews) - 1, componentType=5126, count=4, type="VEC4"))
  orig_prim = doc.meshes[0].primitives[0]
  # Prim 0 has COLOR_0, prim 1 does not; both share material 0.
  prim_plain = pygltflib.Primitive(
    attributes=pygltflib.Attributes(
      POSITION=orig_prim.attributes.POSITION,
      NORMAL=orig_prim.attributes.NORMAL,
      TEXCOORD_0=orig_prim.attributes.TEXCOORD_0,
    ),
    indices=orig_prim.indices,
    material=orig_prim.material,
  )
  orig_prim.attributes.COLOR_0 = len(doc.accessors) - 1
  doc.meshes[0].primitives.append(prim_plain)
  doc.buffers[0].byteLength = len(blob) + len(colors)
  doc.set_binary_blob(blob + colors)
  doc.save_binary(str(tmp_path / "shared_mat.glb"))

  s = rw.formats.gltf.load(tmp_path / "shared_mat.glb", cache=None)
  assert s.ninstance == 2
  m0, m1 = int(s.instances.material[0]), int(s.instances.material[1])
  assert m0 != m1
  flags0 = int(s.materials.ext_flags[m0])
  flags1 = int(s.materials.ext_flags[m1])
  assert bool(flags0 & rw.scene.MaterialFlags.VERTEX_COLOR) is True
  assert bool(flags1 & rw.scene.MaterialFlags.VERTEX_COLOR) is False


def test_openpbr_extensions_transmission_volume_sheen_specular_anisotropy_clearcoat(tmp_path):
  """Direct glTF loading preserves canonical OpenPBR transmission/IOR/volume (no alpha downgrade),
  sheen/fuzz, specular weight/color, anisotropy strength/rotation, and clearcoat textures."""
  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  doc.materials[0].extensions = {
    "KHR_materials_ior": {"ior": 1.45},
    "KHR_materials_transmission": {"transmissionFactor": 0.85, "transmissionTexture": {"index": 0}},
    "KHR_materials_volume": {
      "thicknessFactor": 0.25,
      "attenuationDistance": 0.6,
      "attenuationColor": [0.2, 0.8, 0.4],
    },
    "KHR_materials_sheen": {
      "sheenColorFactor": [0.6, 0.3, 0.15],
      "sheenRoughnessFactor": 0.4,
    },
    "KHR_materials_specular": {
      "specularFactor": 0.7,
      "specularColorFactor": [0.9, 0.8, 0.7],
    },
    "KHR_materials_anisotropy": {
      "anisotropyStrength": 0.65,
      "anisotropyRotation": 1.2,
    },
    "KHR_materials_clearcoat": {
      "clearcoatFactor": 0.9,
      "clearcoatRoughnessFactor": 0.15,
      "clearcoatTexture": {"index": 0},
      "clearcoatRoughnessTexture": {"index": 0},
      "clearcoatNormalTexture": {"index": 1, "scale": 0.5},
    },
  }
  out = tmp_path / "openpbr.glb"
  doc.save_binary(str(out))

  s = rw.formats.gltf.load(out, cache=None)
  m = s.materials
  idx = int(s.instances.material[0])
  # Transmission + volume: true OpenPBR transmission, solid (not thin-walled), NOT alpha BLEND.
  assert int(m.ext_alpha_mode[idx]) == int(rw.scene.AlphaMode.OPAQUE)
  assert m.geometry_opacity[idx] == pytest.approx(1.0)
  assert m.transmission_weight[idx] == pytest.approx(0.85)
  assert int(m.geometry_thin_walled[idx]) == 0
  assert m.specular_ior[idx] == pytest.approx(1.45)
  np.testing.assert_allclose(m.transmission_color[idx], [0.2, 0.8, 0.4], atol=1e-6)
  assert int(m.tex[idx, rw.scene.Slot.TRANSMISSION_WEIGHT]) >= 0
  assert int(m.ext_flags[idx]) & int(rw.scene.MaterialFlags.TRANSMISSION_TINT)
  assert int(m.ext_flags[idx]) & int(rw.scene.MaterialFlags.COAT_GLTF)
  # Specular & clearcoat scalars.
  assert m.specular_weight[idx] == pytest.approx(0.7)
  np.testing.assert_allclose(m.specular_color[idx], [0.9, 0.8, 0.7], atol=1e-6)
  assert m.coat_weight[idx] == pytest.approx(0.9)
  assert m.coat_roughness[idx] == pytest.approx(0.15)
  assert m.ext_anisotropy_rotation[idx] == pytest.approx(1.2)
  # OpenPbrExtras: volume depth, sheen/fuzz, anisotropy, clearcoat textures.
  ex_idx = int(m.extras[idx])
  assert ex_idx >= 0
  ex = s.material_extras
  assert ex.transmission_depth[ex_idx] == pytest.approx(0.6)
  assert ex.fuzz_weight[ex_idx] == pytest.approx(0.6)
  np.testing.assert_allclose(ex.fuzz_color[ex_idx], [1.0, 0.5, 0.25], atol=1e-6)
  assert ex.fuzz_roughness[ex_idx] == pytest.approx(0.16)
  assert ex.specular_roughness_anisotropy[ex_idx] == pytest.approx(0.65)
  from raywarp.scene.model.material import INPUTS

  bound_extra = {INPUTS[int(inp)] for inp in ex.tex_input.tolist()}
  assert {"coat_weight", "coat_roughness", "geometry_coat_normal"} <= bound_extra


def test_orthographic_camera_and_triangle_strip_fan(tmp_path):
  """Orthographic cameras and TRIANGLE_STRIP / TRIANGLE_FAN primitives load."""
  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  # Add an orthographic camera.
  doc.cameras.append(
    pygltflib.Camera(
      type="orthographic",
      orthographic=pygltflib.Orthographic(xmag=2.5, ymag=1.5, znear=0.2, zfar=50.0),
    )
  )
  cam_node = pygltflib.Node(name="OrthoCam", camera=len(doc.cameras) - 1, translation=[0.0, 2.0, 5.0])
  doc.nodes.append(cam_node)
  doc.scenes[0].nodes.append(len(doc.nodes) - 1)

  # Convert prim 0 to TRIANGLE_STRIP (4 vertices -> 2 triangles) and add a TRIANGLE_FAN primitive.
  blob = doc.binary_blob()
  blob += b"\0" * (-len(blob) % 4)
  strip_idx = np.array([0, 1, 3, 2], np.uint16).tobytes()
  fan_idx = np.array([0, 1, 2, 3], np.uint16).tobytes()
  bv_strip = len(doc.bufferViews)
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(strip_idx)))
  blob += strip_idx
  bv_fan = len(doc.bufferViews)
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(fan_idx)))
  blob += fan_idx
  acc_strip = len(doc.accessors)
  doc.accessors.append(pygltflib.Accessor(bufferView=bv_strip, componentType=5123, count=4, type="SCALAR"))
  acc_fan = len(doc.accessors)
  doc.accessors.append(pygltflib.Accessor(bufferView=bv_fan, componentType=5123, count=4, type="SCALAR"))

  orig = doc.meshes[0].primitives[0]
  orig.mode = 5  # TRIANGLE_STRIP
  orig.indices = acc_strip
  doc.meshes[0].primitives.append(
    pygltflib.Primitive(
      attributes=orig.attributes,
      indices=acc_fan,
      material=orig.material,
      mode=6,  # TRIANGLE_FAN
    )
  )
  doc.buffers[0].byteLength = len(blob)
  doc.set_binary_blob(blob)
  out = tmp_path / "strip_fan_ortho.glb"
  doc.save_binary(str(out))

  s = rw.formats.gltf.load(out, cache=None)
  assert s.ninstance == 2
  assert len(s.meshes.tris) == 4  # 2 tris from strip + 2 tris from fan
  assert s.ncamera == 1
  cam = s.cameras.get(0)
  assert cam.projection == int(rw.scene.Projection.ORTHOGRAPHIC)
  assert cam.horizontal_aperture == pytest.approx(5.0)
  assert cam.vertical_aperture == pytest.approx(3.0)
  assert cam.near == pytest.approx(0.2) and cam.far == pytest.approx(50.0)


def test_ext_texture_webp_embedded_and_external(tmp_path):
  """`EXT_texture_webp` decodes embedded GLB WebP and external `.webp` textures (with
  `texture.source = None` and `extensionsRequired = ["EXT_texture_webp"]`)."""
  import io

  from PIL import Image

  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  blob = bytearray(doc.binary_blob())
  if len(blob) % 4:
    blob.extend(b"\0" * (4 - len(blob) % 4))

  # 1. Embedded lossless WebP image for baseColor texture 0 (source=None, only EXT_texture_webp).
  buf = io.BytesIO()
  Image.fromarray(np.full((4, 4, 3), (42, 180, 96), np.uint8)).save(buf, format="WEBP", lossless=True)
  webp_bytes = buf.getvalue()
  bv_idx = len(doc.bufferViews)
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(webp_bytes)))
  blob.extend(webp_bytes)
  img_embedded = len(doc.images)
  doc.images.append(pygltflib.Image(bufferView=bv_idx, mimeType="image/webp"))
  doc.textures[0].source = None
  doc.textures[0].extensions = {"EXT_texture_webp": {"source": img_embedded}}

  # 2. External lossless WebP image for normal texture 1 (preferred over fallback PNG source).
  ext_webp = tmp_path / "ext_normal.webp"
  Image.fromarray(np.full((4, 4, 3), (128, 128, 255), np.uint8)).save(ext_webp, format="WEBP", lossless=True)
  img_ext = len(doc.images)
  doc.images.append(pygltflib.Image(uri="ext_normal.webp", mimeType="image/webp"))
  doc.textures[1].extensions = {"EXT_texture_webp": {"source": img_ext}}

  doc.extensionsUsed = sorted({*(doc.extensionsUsed or []), "EXT_texture_webp"})
  doc.extensionsRequired = ["EXT_texture_webp"]
  doc.buffers[0].byteLength = len(blob)
  doc.set_binary_blob(bytes(blob))
  glb = tmp_path / "webp.glb"
  doc.save_binary(str(glb))

  s = rw.formats.gltf.load(glb, cache=None)
  mid = int(s.instances.material[0])
  base_tex = int(s.materials.tex[mid, rw.scene.Slot.BASE_COLOR])
  norm_tex = int(s.materials.tex[mid, rw.scene.Slot.GEOMETRY_NORMAL])
  assert base_tex >= 0 and norm_tex >= 0
  base_img = s.images.level(int(s.textures.image[base_tex]), 0)
  norm_img = s.images.level(int(s.textures.image[norm_tex]), 0)
  assert base_img[0, 0, :3].tolist() == [42, 180, 96]
  assert norm_img[0, 0, :3].tolist() == [128, 128, 255]


def test_khr_mesh_quantization_with_webp_and_strided_integer_attributes(tmp_path):
  """int16 positions, int8 normals (strided) and uint16 UVs with a texture transform load and
  render."""
  import io

  from PIL import Image

  quad_glb(tmp_path / "quad.glb")
  doc = pygltflib.GLTF2().load(str(tmp_path / "quad.glb"))
  blob = bytearray(doc.binary_blob())

  def _pad4() -> None:
    if len(blob) % 4:
      blob.extend(b"\0" * (4 - len(blob) % 4))

  # Quantized normalized SHORT POSITION (6 bytes/vert packed at byteStride=8).
  pos_q = np.array([[-16384, -16384, 0], [16384, -16384, 0], [16384, 16384, 0], [-16384, 16384, 0]], np.int16)
  pos_padded = np.zeros((4, 4), np.int16)
  pos_padded[:, :3] = pos_q
  _pad4()
  bv_pos = len(doc.bufferViews)
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=pos_padded.nbytes, byteStride=8))
  blob.extend(pos_padded.tobytes())
  acc_pos = len(doc.accessors)
  doc.accessors.append(pygltflib.Accessor(bufferView=bv_pos, componentType=5122, count=4, type="VEC3", normalized=True))

  # Quantized normalized BYTE NORMAL (3 bytes/vert packed at byteStride=4, slightly off unit len).
  nrm_q = np.array([[73, 73, 73]] * 4, np.int8)  # length ~= 0.995 before renormalization
  nrm_padded = np.zeros((4, 4), np.int8)
  nrm_padded[:, :3] = nrm_q
  _pad4()
  bv_nrm = len(doc.bufferViews)
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=nrm_padded.nbytes, byteStride=4))
  blob.extend(nrm_padded.tobytes())
  acc_nrm = len(doc.accessors)
  doc.accessors.append(pygltflib.Accessor(bufferView=bv_nrm, componentType=5120, count=4, type="VEC3", normalized=True))

  # Quantized unnormalized UNSIGNED_SHORT TEXCOORD_0 + KHR_texture_transform scale.
  uv_q = np.array([[0, 0], [1000, 0], [1000, 1000], [0, 1000]], np.uint16)
  _pad4()
  bv_uv = len(doc.bufferViews)
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=uv_q.nbytes, byteStride=4))
  blob.extend(uv_q.tobytes())
  acc_uv = len(doc.accessors)
  doc.accessors.append(pygltflib.Accessor(bufferView=bv_uv, componentType=5123, count=4, type="VEC2", normalized=False))

  # Embedded WebP baseColor texture.
  wbuf = io.BytesIO()
  Image.fromarray(np.full((4, 4, 3), (210, 80, 40), np.uint8)).save(wbuf, format="WEBP", lossless=True)
  _pad4()
  bv_img = len(doc.bufferViews)
  doc.bufferViews.append(pygltflib.BufferView(buffer=0, byteOffset=len(blob), byteLength=len(wbuf.getvalue())))
  blob.extend(wbuf.getvalue())
  img_webp = len(doc.images)
  doc.images.append(pygltflib.Image(bufferView=bv_img, mimeType="image/webp"))
  doc.textures[0].source = None
  doc.textures[0].extensions = {"EXT_texture_webp": {"source": img_webp}}
  doc.materials[0].pbrMetallicRoughness.baseColorTexture.extensions = {"KHR_texture_transform": {"scale": [0.001, 0.001]}}

  prim = doc.meshes[0].primitives[0]
  prim.attributes.POSITION = acc_pos
  prim.attributes.NORMAL = acc_nrm
  prim.attributes.TEXCOORD_0 = acc_uv
  doc.extensionsUsed = ["KHR_mesh_quantization", "KHR_texture_transform", "EXT_texture_webp"]
  doc.extensionsRequired = ["KHR_mesh_quantization", "EXT_texture_webp"]
  doc.buffers[0].byteLength = len(blob)
  doc.set_binary_blob(bytes(blob))
  glb = tmp_path / "simready_like.glb"
  doc.save_binary(str(glb))

  # Direct load + GPU upload + render.
  s = rw.formats.gltf.load(glb, cache=None)
  m = s.meshes.get(int(s.instances.mesh[0]))
  expected_pos = pos_q.astype(np.float32) / 32767.0
  np.testing.assert_allclose(m.points, expected_pos, atol=1e-5)
  np.testing.assert_allclose(np.linalg.norm(m.normals, axis=-1), 1.0, atol=1e-5)
  gpu = rw.upload(s, device="cpu")
  assert gpu.ninstance == 1


@pytest.mark.parametrize(
  "data", [b"", b"plain text", b"\xff\xfe\x00", b"glTF" + struct.pack("<IIII", 2, 24, 4, 0x4E4F534A) + b"{]  "]
)
@pytest.mark.parametrize("suffix", [".glb", ".gltf"])
def test_a_damaged_file_is_named(tmp_path, data, suffix):
  bad = tmp_path / f"bad{suffix}"
  bad.write_bytes(data)
  message = rf"bad\{suffix}: not a glTF file, or a damaged one"
  with pytest.raises(ValueError, match=message):
    rw.formats.gltf.load(bad, cache=None)
  with pytest.raises(SystemExit, match=message):
    cli.main(["convert", str(bad), str(tmp_path / "out.xml")])
