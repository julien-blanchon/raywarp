"""Regression tests for W8-NoBypass: core `pillow`, fail-loud MaterialX & sound `mtlx_direct`,
visible MDL/MaterialX compile errors, fail-loud missing OpenEXR/PIL, deterministic `.rayw`
compression codec, and explicit `LoadReport` drops/approximations in glTF & Blender."""

from __future__ import annotations

import base64
import builtins
import importlib.util
import json
import sys
import tomllib
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import raywarp as rw
from raywarp.formats.gltf import to_scene as gltf_to_scene
from raywarp.scene.images import decode as imaging
from raywarp.scene.images import exr

ROOT = Path(__file__).resolve().parents[2]


# ---------------------------------------------------------------------------
# 1. Core `pillow` dependency in `pyproject.toml`
# ---------------------------------------------------------------------------


def test_pyproject_pillow_in_core_dependencies_and_extras_clean() -> None:
  cfg = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
  core_deps = cfg["project"]["dependencies"]
  extras = cfg["project"]["optional-dependencies"]

  assert "pillow" in core_deps
  assert "numpy" in core_deps
  assert any(d.startswith("warp-lang") for d in core_deps)

  for extra_name in ("mujoco", "newton", "usd", "video"):
    assert extra_name in extras, f"extra {extra_name!r} is documented"
    assert "pillow" not in extras[extra_name], f"redundant pillow in extra {extra_name!r}"
  assert all(extras.values()), "an extra without packages does nothing"

  assert "materialx==1.39.5" in extras["usd"]
  assert any(d.startswith("openexr") for d in extras["usd"])


# ---------------------------------------------------------------------------
# 2. Fail-Loud MaterialX + Sound `mtlx_direct` + No Silent MDL Fallback
# ---------------------------------------------------------------------------


def _block_materialx(monkeypatch: pytest.MonkeyPatch) -> None:
  """Makes the `MaterialX` package missing."""
  from raywarp.formats.usd import materials

  monkeypatch.setitem(sys.modules, "MaterialX", None)
  monkeypatch.delitem(sys.modules, "raywarp.formats.usd.materials.materialx", raising=False)
  monkeypatch.delattr(materials, "materialx", raising=False)


def _write_tiny_png(path: Path) -> Path:
  Image.fromarray(np.full((4, 4, 3), 180, dtype=np.uint8), mode="RGB").save(path)
  return path


def test_select_has_no_silent_fallbacks_and_raises_import_error_without_materialx(
  tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
  pxr = pytest.importorskip("pxr")
  import raywarp.formats.usd as usd
  from raywarp.formats.usd.materials import select

  assert not hasattr(select, "_WARNED_NO_MATERIALX")
  assert not hasattr(select, "_mdl_fallback_inputs")

  stage = pxr.Usd.Stage.CreateNew(str(tmp_path / "mtlx_no_pkg.usda"))
  pxr.UsdGeom.SetStageUpAxis(stage, pxr.UsdGeom.Tokens.z)
  mesh = pxr.UsdGeom.Mesh.Define(stage, "/Q")
  mesh.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0)])
  mesh.CreateFaceVertexCountsAttr([4])
  mesh.CreateFaceVertexIndicesAttr([0, 1, 2, 3])

  # Unsupported ND_* shader + sibling UsdPreviewSurface must NOT silently fall back to preview!
  mat = pxr.UsdShade.Material.Define(stage, "/Looks/M")
  sh = pxr.UsdShade.Shader.Define(stage, "/Looks/M/GltfPbr")
  sh.CreateIdAttr("ND_gltf_pbr_surfaceshader")
  sh.CreateInput("base_color", pxr.Sdf.ValueTypeNames.Color3f).Set((0.8, 0.2, 0.1))
  mat.CreateSurfaceOutput("mtlx").ConnectToSource(sh.CreateOutput("out", pxr.Sdf.ValueTypeNames.Token))
  prev = pxr.UsdShade.Shader.Define(stage, "/Looks/M/Preview")
  prev.CreateIdAttr("UsdPreviewSurface")
  prev.CreateInput("diffuseColor", pxr.Sdf.ValueTypeNames.Color3f).Set((0.2, 0.2, 0.2))
  mat.CreateSurfaceOutput().ConnectToSource(prev.CreateOutput("surface", pxr.Sdf.ValueTypeNames.Token))
  pxr.UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(mat)
  stage.GetRootLayer().Save()

  _block_materialx(monkeypatch)
  with pytest.raises(ImportError, match=r"ND_gltf_pbr_surfaceshader.*materialx.*raywarp\[usd\]"):
    usd.read(stage)


# ---------------------------------------------------------------------------
# 3. Fail-Loud Missing `OpenEXR` / `PIL` in `exr.py` and `decode.py`
# ---------------------------------------------------------------------------


def test_missing_openexr_and_pil_raise_import_error_loudly(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
  exr_path = tmp_path / "env.exr"
  exr_path.write_bytes(b"\x76\x2f\x31\x01")  # EXR magic header
  png_path = _write_tiny_png(tmp_path / "albedo.png")

  # Missing OpenEXR raises ImportError in exr._require, decode.probe, and decode.decode_base.
  real_find_spec = importlib.util.find_spec
  monkeypatch.setattr(importlib.util, "find_spec", lambda name, *a: None if name == "OpenEXR" else real_find_spec(name, *a))
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    exr.read_header(str(exr_path))
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    exr.decode(str(exr_path))
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    imaging.probe(imaging.ImageSource(path=str(exr_path)))
  fake_info = imaging.ImageInfo(width=2, height=2, channels=4, pixel=rw.scene.PixelType.F32)
  with pytest.raises(ImportError, match=r"OpenEXR.*raywarp\[usd\]"):
    imaging.decode_base(imaging.ImageSource(path=str(exr_path)), fake_info)

  # Missing PIL raises ImportError (never swallowed into 1x1 mid-grey) in probe and decode_base.
  monkeypatch.undo()
  real_import = builtins.__import__

  def _no_pil(name: str, *args: object, **kwargs: object) -> object:
    if name == "PIL" or name.startswith("PIL."):
      raise ModuleNotFoundError("No module named 'PIL'", name="PIL")
    return real_import(name, *args, **kwargs)  # pyrefly: ignore[bad-argument-type]

  monkeypatch.setattr(builtins, "__import__", _no_pil)
  with pytest.raises(ImportError, match="PIL"):
    imaging.probe(imaging.ImageSource(path=str(png_path)))
  u8_info = imaging.ImageInfo(width=4, height=4, channels=4, pixel=rw.scene.PixelType.U8)
  with pytest.raises(ImportError, match="PIL"):
    imaging.decode_base(imaging.ImageSource(path=str(png_path)), u8_info)

  # Corrupt/missing files still degrade gracefully (OSError/ValueError) when decoders exist.
  monkeypatch.undo()
  missing_info = imaging.probe(imaging.ImageSource(path=str(tmp_path / "does_not_exist.png")))
  assert missing_info.error
  assert (missing_info.width, missing_info.height) == (1, 1)


# ---------------------------------------------------------------------------
# 4. Explicit `LoadReport.dropped` in glTF (`to_scene.py`)
# ---------------------------------------------------------------------------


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


# ---------------------------------------------------------------------------
# 5. Explicit `LoadReport.dropped` / `approximated` in Blender (`_blend_export.py` & `blend.py`)
# ---------------------------------------------------------------------------


class _FakeSock:
  def __init__(self, name: str, default: object = 0.0, link: object = None) -> None:
    self.name = name
    self.default_value = default
    self.links = [link] if link is not None else []
    self.is_linked = link is not None


class _FakeLink:
  def __init__(self, from_node: object, from_socket: object = None) -> None:
    self.from_node = from_node
    self.from_socket = from_socket or _FakeSock("Out")


class _FakeInputs(dict[str, _FakeSock]):
  def __getitem__(self, key: str | int) -> _FakeSock:
    if isinstance(key, int):
      return list(self.values())[key]
    return super().__getitem__(key)


class _FakeNode:
  def __init__(self, ntype: str, inputs: dict[str, _FakeSock] | None = None, **extra: object) -> None:
    self.type = ntype
    self.inputs = _FakeInputs(inputs or {})
    for k, v in extra.items():
      setattr(self, k, v)
