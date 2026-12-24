"""The fence around raywarp's private uses of Warp: every one is listed here and checked
against the installed Warp, so a new Warp release (`WARP_VERSIONS`) is
validated by running this file with it; a private use missing from the lists fails
`test_every_private_use_is_fenced`.
"""

from __future__ import annotations

import importlib
import inspect
import re
import tomllib
from pathlib import Path
from typing import Final

import pytest
import warp as wp
import warp._src.codegen
import warp._src.context

import raywarp.core
from raywarp import _warp_private
from raywarp._warp_versions import WARP_VERSIONS

ROOT: Final = Path(__file__).resolve().parents[2]
PACKAGE: Final = ROOT / "raywarp"
NATIVE: Final = Path(wp.__file__).parent / "native"

# The C++ of Warp's native headers that raywarp's preambles use (trace/accel/nodes.py,
# trace/accel/packed.py: the BVH and mesh internals; the public math types and functions are not
# listed).
CPP: Final = (
  "BVHPackedNodeHalf",
  "bvh_load_node",
  "bvh_get",
  "mesh_get",
  "bvh_query_node_is_leaf",
  "bvh_query_node_lower_payload",
  "bvh_query_node_upper_payload",
  "bvh_query_node_pack",
  "mesh_query_ray_intersect_aabb",
  "mesh_query_ray_safe_dir",
  "mesh_query_ray_use_fast_aabb",
  "diff_product",
  "max_dim",
  "sign_mask",
  "xorf",
  "BVH_QUERY_STACK_SIZE",
  "WP_TILE_BLOCK_DIM",
)
# `wp::` names of the preambles that are Warp's public device API (not fenced).
CPP_PUBLIC: Final = frozenset(
  {"vec2", "vec2i", "vec3", "vec4", "vec4ui", "uint32", "uint64", "cross", "dot", "normalize", "atomic_add"}
)
# Fields of Warp's native BVH / Mesh / packed-node structs the preambles read.
CPP_FIELDS: Final = {
  "bvh.h": ("node_lowers", "node_uppers", "primitive_indices", "num_nodes", "max_nodes", "max_depth"),
  "mesh.h": ("points", "indices", "bvh"),
}
# Private Python of Warp: (name in raywarp's source, where it is used).
PYTHON: Final = (
  ("warp._src.codegen", "module_lock (_codegen_lock)"),
  ("warp._src.context", "_warp_private / module_lock / viewer/watch (runtime, Module._compile)"),
  ("_cls.vars", "_warp_private / bake_cache (struct instance fields)"),
  ("_generate_mipmap_chain", "textures.MipTexture2D (override)"),
)


def _sources() -> dict[Path, str]:
  return {p: p.read_text() for p in PACKAGE.rglob("*.py")}


def _headers() -> str:
  return "\n".join(p.read_text(errors="replace") for p in sorted(NATIVE.glob("*.h")))


def test_cpp_private_uses_exist_in_the_installed_warp() -> None:
  text = _headers()
  missing = [name for name in CPP if not re.search(rf"\b{name}\b", text)]
  for header, fields in CPP_FIELDS.items():
    body = (NATIVE / header).read_text()
    missing += [f"{header}:{f}" for f in fields if not re.search(rf"\b{f}\b\s*;", body) and f"{f};" not in body]
  assert not missing, f"Warp {wp.__version__} lacks: {missing}"


def test_python_private_uses_exist_in_the_installed_warp() -> None:
  wp.init()
  assert hasattr(warp._src.context, "runtime")
  runtime = warp._src.context.runtime
  assert runtime is not None
  # viewer/watch wraps it: (module, device, ...) -> True when it compiled, False on a cache hit.
  compile_module = warp._src.context.Module._compile
  assert inspect.signature(compile_module).return_annotation in (bool, "bool")
  assert "compilation was performed" in " ".join((inspect.getdoc(compile_module) or "").split())
  assert callable(getattr(wp.Texture2D, "_generate_mipmap_chain", None))

  @wp.struct
  class _S:
    a: int

  assert list(type(_S())._cls.vars) == ["a"]  # pyrefly: ignore[missing-attribute]  # the private field table
  assert callable(getattr(warp._src.codegen._codegen_lock, "_is_owned", None))


def test_the_shared_accessors_match_the_installed_warp() -> None:
  """`raywarp._warp_private` reads what the installed Warp has."""
  wp.init()
  _warp_private.require_compatible()
  assert _warp_private.warp_runtime().core is not None

  @wp.struct
  class _Struct:
    x: int

  for struct in (_Struct(), type(_Struct())):
    assert list(_warp_private.struct_vars(struct)) == ["x"]


def test_warps_destructor_frees_a_texture_made_through_the_driver() -> None:
  """`MipTexture2D` leaves its CUDA array and texture object to Warp's destructor."""
  free = inspect.getsource(wp.Texture.__del__)
  assert "wp_texture_object_destroy_device(self.device.context, self._tex_handle)" in free
  assert "if self._array_handle and self._array_owner:" in free
  assert re.search(r"wp_texture_destroy_device\(\s*self.device.context, self._array_handle, self._is_mipmapped\s*\)", free)


# Patterns of private Python uses of Warp in raywarp's source (each match must be fenced).
_PRIVATE_PY: Final = re.compile(
  r"\b(?:warp|wp)\._src\.[a-z_]+|\._cls\.vars|_detach_references|_(?:upload|generate)_mipmap_chain|\bcore\.(wp_\w+)"
)


def test_every_private_use_is_fenced() -> None:
  """A new private use of Warp (a `warp._src` import, a private attribute, a native runtime call,
  a `wp::` internal) is in the lists above, and every listed one is still used."""
  sources = _sources()
  text = "\n".join(sources.values())
  found = {m.group(1) or m.group(0).replace("wp._src", "warp._src").lstrip(".") for m in _PRIVATE_PY.finditer(text)}
  found |= {f"warp._src.{name}" for name in re.findall(r"^\s*from warp\._src import (\w+)", text, re.MULTILINE)}
  fenced = {name for name, _ in PYTHON}
  assert found <= fenced, sorted(found - fenced)
  assert fenced <= found, f"listed but no longer used: {sorted(fenced - found)}"
  cpp = {m for text in sources.values() for m in re.findall(r"\bwp::([A-Za-z_]\w*)", text)}
  cpp |= {m for text in sources.values() for m in re.findall(r"\b(BVH_[A-Z_]+|WP_TILE_[A-Z_]+)\b", text)}
  unfenced = cpp - set(CPP) - CPP_PUBLIC - {"BVH", "Mesh"}
  assert not unfenced, sorted(unfenced)


def test_pyproject_requires_the_supported_warp_releases() -> None:
  """pyproject.toml's requirement is `WARP_VERSIONS`: from the first to the last, without the
  release families between them that are not in it."""
  deps = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]["dependencies"]
  families = [tuple(map(int, v.split(".")[:2])) for v in WARP_VERSIONS]
  assert len({major for major, _ in families}) == 1
  between = range(families[0][1], families[-1][1])
  left_out = [f"!={families[0][0]}.{minor}.*" for minor in between if (families[0][0], minor) not in families]
  spec = ",".join([f">={WARP_VERSIONS[0]}", *left_out, f"<={WARP_VERSIONS[-1]}"])
  assert [d for d in deps if d.startswith("warp-lang")] == [f"warp-lang{spec}"]


@pytest.mark.parametrize("version", ["1.17.2", "1.18.3", "1.19.0", "1.20.2", "1.21.0", "2.0.0", "unknown"])
def test_another_warp_release_is_refused_on_import(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
  monkeypatch.setattr(wp, "__version__", version)
  with pytest.raises(RuntimeError, match=re.escape(f"warp-lang {', '.join(WARP_VERSIONS)}; found {version}")):
    importlib.reload(raywarp.core)


@pytest.mark.parametrize("version", [*WARP_VERSIONS, f"{WARP_VERSIONS[0]}+owned"])
def test_a_supported_warp_release_is_accepted(monkeypatch: pytest.MonkeyPatch, version: str) -> None:
  monkeypatch.setattr(wp, "__version__", version)
  _warp_private.require_compatible()
