"""The MDL prefetch (parallel lanes, lazy bake images), the bake keys and the failure paths."""

from __future__ import annotations

import dataclasses

import numpy as np
import pytest
from rw_helpers import bind, new_stage, quad, write_png
from rw_helpers import material_named as _material
from rw_helpers import mdl_material as _shader

pytest.importorskip("pxr")

from pxr import Sdf, Usd, UsdShade

import raywarp.formats.usd
from raywarp.cache import paths as cache_paths
from raywarp.formats.usd.materials.mdl import bake, converter, sdk
from raywarp.formats.usd.materials.mdl.converter import ERROR
from raywarp.formats.usd.materials.mdl.values import UnsupportedError

# A baked roughness (sin is not affine in the texel) scaled by `k`, through a module function.
SIN_BODY = """mdl 1.6;
import ::df::*;
import ::math::*;
import ::state::*;
import ::tex::*;
float pattern(float x) {{ return math::sin(x * {k}); }}
export material {name}(uniform texture_2d T = texture_2d("./t.png", ::tex::gamma_linear))
 = let {{
  float R = pattern(tex::lookup_float4(T, float2(state::texture_coordinate(0).x, state::texture_coordinate(0).y)).x);
}} in material(surface: material_surface(scattering: df::custom_curve_layer(normal_reflectivity: 0.04,
  layer: df::microfacet_ggx_vcavities_bsdf(roughness_u: R * R, roughness_v: R * R), base: df::diffuse_reflection_bsdf())));
"""


def _stage(tmp_path, n: int = 3, bound: bool = True):
  """A stage of `n` quads, each bound (or not) to its own baked material."""
  stage = new_stage(tmp_path)
  img = (np.arange(16).astype(np.uint8).reshape(4, 4) * 16).astype(np.uint8)
  write_png(tmp_path / "t.png", img)
  for i in range(n):
    (tmp_path / f"M{i}.mdl").write_text(SIN_BODY.format(name=f"M{i}", k=1.0 + i))
    mat = _shader(stage, f"/Looks/M{i}", f"M{i}.mdl", f"M{i}")
    if bound:
      bind(quad(stage, f"/Q{i}"), mat)
  stage.Save()
  return stage


def _images(tmp_path, cache=None):
  """The built scene's images (level 0) and the read's report."""
  b = raywarp.formats.usd.read(tmp_path / "scene.usda", mdl_cache=cache)
  s = b.build()
  return [np.asarray(s.images.level(i)) for i in range(len(s.images))], b


def test_prefetch_lanes_are_bit_identical_to_the_serial_path(tmp_path, monkeypatch):
  """Many lanes, read repeatedly, give the serial conversion's images and materials bit for bit
  (each lane works in its own transactions)."""
  _stage(tmp_path, n=12)
  monkeypatch.setattr(converter, "process_cores", lambda: 8)
  runs = [_images(tmp_path) for _ in range(3)]
  monkeypatch.setattr(converter, "process_cores", lambda: 1)
  serial, sb = _images(tmp_path)
  for images, b in runs:
    assert len(images) == len(serial) == 12
    for a, c in zip(images, serial, strict=True):
      np.testing.assert_array_equal(a, c)
    assert [_material(b, "/Looks/" + f"M{i}") for i in range(12)] == [_material(sb, "/Looks/" + f"M{i}") for i in range(12)]


def test_unbound_shaders_are_not_prefetched_and_add_no_image(tmp_path):
  """A material no prim binds is neither baked nor imaged (the prefetch follows bindings; images
  are added when a slot binds a bake)."""
  _stage(tmp_path, n=2, bound=False)
  stage = Usd.Stage.Open(str(tmp_path / "scene.usda"))
  bind(quad(stage, "/Q0"), UsdShade.Material(stage.GetPrimAtPath("/Looks/M0")))
  stage.Save()
  cache = tmp_path / "cache"
  images, _ = _images(tmp_path, cache)
  assert len(images) == 1 and len(list((cache / "mdl").glob("*.npy"))) == 1


def test_instances_convert_their_prototype_shader_once(tmp_path):
  """Instance proxies of one prototype share its shader's conversion (memoised at the
  prototype's path)."""
  _stage(tmp_path, n=1)
  stage = Usd.Stage.Open(str(tmp_path / "scene.usda"))
  for i in range(3):
    prim = stage.DefinePrim(f"/I{i}")
    prim.GetReferences().AddInternalReference("/Q0")
    prim.SetInstanceable(True)
  stage.Save()
  b = raywarp.formats.usd.read(tmp_path / "scene.usda")
  assert b.report.counts["mdl.distilled"] == 1


def test_an_unsupported_step_is_a_reported_error_material_and_a_bug_raises(tmp_path, monkeypatch):
  """A step failing with a material error (an MDL construct the evaluators cannot represent)
  leaves the stage read going: the material is the magenta ERROR with
  `mdl.unsupported:<message>(error)`. Any other exception (a programming error) raises."""
  _stage(tmp_path, n=2)

  def unsupported(*args, **kwargs):
    raise UnsupportedError("boom")

  monkeypatch.setattr(converter, "readers", unsupported)
  b = raywarp.formats.usd.read(tmp_path / "scene.usda")
  assert b.report.dropped["mdl.unsupported:boom(error)"] == 2
  assert _material(b, "/Looks/M0") == dataclasses.replace(ERROR, name="/Looks/M0")

  def bug(*args, **kwargs):
    raise RuntimeError("bug")

  monkeypatch.setattr(converter, "readers", bug)
  with pytest.raises(RuntimeError, match="bug"):
    raywarp.formats.usd.read(tmp_path / "scene.usda")


def test_prefetch_lanes_need_no_linux_affinity(monkeypatch):
  """The lane count reads the process's cores on every platform the bundled SDK ships for: macOS
  and Windows have no `os.sched_getaffinity`."""
  import os
  import sys

  monkeypatch.delattr(os, "sched_getaffinity", raising=False)
  monkeypatch.setattr(sys, "platform", "darwin")
  assert converter.process_cores() >= 1


def test_material_error_keys_are_one_format_on_every_path():
  """A MaterialX error reports its own key (`mtlx.<key>`), whichever step raised it; an MDL
  construct its message, cut."""
  from raywarp.formats.usd.materials.context import MaterialXError

  assert converter.error_key(MaterialXError("unknown_node:ND_x")) == "mtlx.unknown_node:ND_x"
  assert converter.error_key(UnsupportedError("x" * 100)) == "mdl.unsupported:" + "x" * 60


def test_a_failed_or_corrupt_bake_is_reported_not_an_abort(tmp_path, monkeypatch):
  """A corrupt cached bake is a miss (baked again); a bake whose texels the pipeline rejects is
  `bake_failed` (the field unchanged), once."""
  cache = tmp_path / "cache"
  _stage(tmp_path, n=1)
  first, _ = _images(tmp_path, cache)
  for f in (cache / "mdl").rglob("*.*"):
    f.write_bytes(b"garbage") if f.suffix == ".npy" else f.unlink()
  again, _ = _images(tmp_path, cache)
  np.testing.assert_array_equal(first[0], again[0])
  calls = []

  def reject(job, data):
    calls.append(job.key)
    raise ValueError("non-finite texels")

  monkeypatch.setattr(bake, "_finish", reject)
  b = raywarp.formats.usd.read(tmp_path / "scene.usda")
  assert b.report.dropped["mdl.bake_failed.specular_roughness(unchanged)"] == 1 and len(calls) == 1


def test_a_cached_nonfinite_bake_is_still_reported(tmp_path, monkeypatch):
  """A bake with NaN / inf texels is reported `bake_nonfinite` on the read that bakes it and on
  every read of its cache file (the flag is stored with the entry)."""
  cache = tmp_path / "cache"
  _stage(tmp_path, n=1)
  monkeypatch.setattr(bake, "_finite", lambda texels: (texels, True))
  _, first = _images(tmp_path, cache)
  key = next(k for k in first.report.approximated if k.startswith("mdl.bake_nonfinite."))
  monkeypatch.undo()
  for f in (cache / "mdl").rglob("*.*"):
    if f.suffix not in (".npy", ".nonfinite"):
      f.unlink()  # the conversion entries: the read bakes again, from the cached texels
  _, again = _images(tmp_path, cache)
  assert again.report.approximated[key] == first.report.approximated[key]


def test_bake_keys_follow_function_bodies_roots_and_the_sdk(tmp_path, monkeypatch):
  """A module function's body edited, the same module name in two roots with different bodies,
  or another SDK version: each is a new bake, not a stale or wrong one."""
  cache = tmp_path / "cache"
  _stage(tmp_path, n=1)
  first, _ = _images(tmp_path, cache)
  assert len(first) == 1
  # This is an MDL identifier, distinct from the bound USD material's /Looks/M0 path.
  (tmp_path / "M0.mdl").write_text(SIN_BODY.format(name="M0", k=3.0))
  edited, _ = _images(tmp_path, cache)
  assert len(edited) == 1, "the edited MDL fixture must compile and bake"
  assert len(list((cache / "mdl").glob("*.npy"))) == 2 and not np.array_equal(first[0], edited[0])
  monkeypatch.setattr(sdk, "version", lambda: "0.0-other")
  _images(tmp_path, cache)
  assert len(list((cache / "mdl").glob("*.npy"))) == 3


def test_one_module_name_in_two_roots_bakes_twice(tmp_path):
  """Two roots shipping `::Plastic` with different function bodies in one read: two bakes."""
  stage = new_stage(tmp_path)
  write_png(tmp_path / "t.png", (np.arange(16).astype(np.uint8).reshape(4, 4) * 16).astype(np.uint8))
  for d, k in (("a", 1.0), ("b", 2.0)):
    (tmp_path / d).mkdir()
    write_png(tmp_path / d / "t.png", (np.arange(16).astype(np.uint8).reshape(4, 4) * 16).astype(np.uint8))
    (tmp_path / d / "Plastic.mdl").write_text(SIN_BODY.format(name="Plastic", k=k))
    bind(quad(stage, f"/Q{d}"), _shader(stage, f"/Looks/{d}", f"./{d}/Plastic.mdl", "Plastic"))
  stage.Save()
  cache = tmp_path / "cache"
  images, _ = _images(tmp_path, cache)
  assert len(images) == 2 and not np.array_equal(images[0], images[1])


def test_a_wide_gamut_input_bakes_with_its_transfer_and_is_reported(tmp_path):
  """An input texture authored in g22_ap1 reaches the SDK with gamma 2.2 (from the color space
  registry); the bake keeps AP1 primaries: reported."""
  stage = new_stage(tmp_path)
  write_png(tmp_path / "t.png", np.full((4, 4), 128, np.uint8))
  (tmp_path / "G.mdl").write_text(
    SIN_BODY.format(name="G", k=1.0).replace('texture_2d("./t.png", ::tex::gamma_linear)', "texture_2d()")
  )
  mat = _shader(stage, "/Looks/G", "G.mdl", "G", T=(Sdf.ValueTypeNames.Asset, Sdf.AssetPath("t.png")))
  UsdShade.Shader(stage.GetPrimAtPath("/Looks/G/Shader")).GetInput("T").GetAttr().SetColorSpace("g22_ap1_scene")
  bind(quad(stage, "/A"), mat)
  stage.Save()
  images, b = _images(tmp_path)
  assert "mdl.bake_gamut:g22_ap1_scene(primaries as Rec.709)" in b.report.approximated
  # Gamma 2.2: the baked roughness r = sin((128 / 255)^2.2) (stored as r: the sqrt of alpha r^2).
  assert abs(int(images[0][0, 0, 0]) - round(255 * np.sin((128 / 255) ** 2.2))) <= 1


def test_an_unwritable_conversion_cache_warns_and_keeps_the_material(tmp_path, monkeypatch):
  """A cache directory the conversion cache cannot write to is warned about; the material is
  the cold read's."""
  _stage(tmp_path, n=1)
  cold = _material(raywarp.formats.usd.read(tmp_path / "scene.usda"), "/Looks/M0")

  def refuse(*args, **kwargs):
    raise PermissionError("read-only")

  monkeypatch.setattr(cache_paths, "remove_stale", refuse)  # every disk cache write (`write_atomic`)
  with pytest.warns(RuntimeWarning, match="conversion cache not written"):
    b = raywarp.formats.usd.read(tmp_path / "scene.usda", mdl_cache=tmp_path / "cache")
  assert _material(b, "/Looks/M0") == cold


def test_a_conversion_entry_that_does_not_replay_is_a_miss_and_removed(tmp_path):
  """An entry of another schema (or with a bake file gone) converts live, never grey, and is
  removed (then written again)."""
  cache = tmp_path / "cache"
  _stage(tmp_path, n=1)
  first = _material(raywarp.formats.usd.read(tmp_path / "scene.usda", mdl_cache=cache), "/Looks/M0")
  (entry,) = (cache / "mdl").rglob("conv-*/*.json")
  entry.write_text(entry.read_text().replace('"material"', '"materiel"'))
  b = raywarp.formats.usd.read(tmp_path / "scene.usda", mdl_cache=cache)
  assert _material(b, "/Looks/M0") == first and "mdl.disk_cached" not in b.report.counts
  assert '"material"' in entry.read_text()  # written again by the live conversion


def test_conversion_entries_follow_the_converter_code(tmp_path, monkeypatch):
  """The conversion cache is keyed on the digest of the converter's code (`shading.CODE`)."""
  from raywarp.formats.usd.materials.mdl import memo

  cache = tmp_path / "cache"
  _stage(tmp_path, n=1)
  raywarp.formats.usd.read(tmp_path / "scene.usda", mdl_cache=cache)
  assert "mdl.disk_cached" in raywarp.formats.usd.read(tmp_path / "scene.usda", mdl_cache=cache).report.counts
  monkeypatch.setattr(memo, "CODE", (*memo.CODE, "raywarp.cache"))
  b = raywarp.formats.usd.read(tmp_path / "scene.usda", mdl_cache=cache)
  assert "mdl.disk_cached" not in b.report.counts


LOOP_BODY = """mdl 1.6;
import ::df::*;
import ::math::*;
import ::state::*;
float pattern() {
  float s = 0.0;
  for (int i = 1; i <= 4; ++i)
    s += math::sin(state::texture_coordinate(0).x * 6.0 * float(i));
  return s;
}
export material Loop() = let {
  float R = math::saturate(pattern() * 0.2 + 0.5);
} in material(surface: material_surface(scattering: df::custom_curve_layer(normal_reflectivity: 0.04,
  layer: df::microfacet_ggx_vcavities_bsdf(roughness_u: R * R, roughness_v: R * R), base: df::diffuse_reflection_bsdf())));
"""


def test_a_function_reading_the_state_in_its_body_bakes_a_pattern(tmp_path):
  """A non-inlined function (a loop) reading texture_coordinate in its body varies: baked over
  the surface, not one texel."""
  stage = new_stage(tmp_path)
  (tmp_path / "Loop.mdl").write_text(LOOP_BODY)
  bind(quad(stage, "/A"), _shader(stage, "/Looks/L", "Loop.mdl", "Loop"))
  stage.Save()
  images, b = _images(tmp_path)
  assert b.report.counts["mdl.baked"] == 1 and len(images) == 1 and np.ptp(images[0][..., 0]) > 50


def test_a_nvidia_module_function_reading_the_state_bakes_a_pattern(tmp_path):
  """The varying check reads the SDK's semantics, not module names: a plain MDL function of a
  `::nvidia::` module (as vMaterials' helpers are) that reads the state bakes its pattern."""
  stage = new_stage(tmp_path)
  (tmp_path / "nvidia").mkdir()
  body = LOOP_BODY.replace("import ::state::*;", "import ::state::*;\nimport ::nvidia::core_definitions::*;")
  (tmp_path / "nvidia" / "loops.mdl").write_text(body.replace("export material Loop()", "export material Loop()"))
  bind(quad(stage, "/A"), _shader(stage, "/Looks/L", "./nvidia/loops.mdl", "Loop"))
  stage.Save()
  images, b = _images(tmp_path)
  assert b.report.counts["mdl.baked"] == 1 and len(images) == 1 and np.ptp(images[0][..., 0]) > 50


def test_a_prefetch_failing_after_the_loads_raises(tmp_path, monkeypatch):
  """A prefetch whose SDK commit raises is no material error: the read raises (never a material
  silently converted another way)."""
  from raywarp.formats.usd.materials.mdl import load

  _stage(tmp_path, n=2)

  def fail(self):
    raise RuntimeError("commit")

  monkeypatch.setattr(load.Session, "commit", fail)
  with pytest.raises(RuntimeError, match="commit"):
    raywarp.formats.usd.read(tmp_path / "scene.usda")


def test_a_second_read_converts_only_what_changed(tmp_path, monkeypatch):
  """Two reads with the disk cache: the second asks nothing of the converter; after an edit, the
  third asks for the material edited."""
  cache = tmp_path / "cache"
  _stage(tmp_path, n=3)
  first = raywarp.formats.usd.read(tmp_path / "scene.usda", mdl_cache=cache)
  jobs = []
  convert = converter.convert
  monkeypatch.setattr(converter, "convert", lambda ctx, js, *a: (jobs.append(len(js)), convert(ctx, js, *a))[1])
  second = raywarp.formats.usd.read(tmp_path / "scene.usda", mdl_cache=cache)
  assert jobs == [] and second.report.counts["mdl.disk_cached"] == 3 and second.materials == first.materials
  (tmp_path / "M1.mdl").write_text(SIN_BODY.format(name="M1", k=9.0))
  third = raywarp.formats.usd.read(tmp_path / "scene.usda", mdl_cache=cache)
  assert jobs == [1] and third.report.counts["mdl.disk_cached"] == 2


def test_a_library_module_is_kept_until_one_appears_beside_the_stage(tmp_path, monkeypatch):
  """A module found on a library path (`OmniPBR.mdl`) was looked for beside the stage in vain: its
  bake is in the disk cache all the same; one appearing there is a change."""
  library, scene = tmp_path / "library", tmp_path / "scene"
  library.mkdir()
  scene.mkdir()
  monkeypatch.setenv("MDL_USER_PATH", str(library))
  write_png(library / "t.png", (np.arange(16).astype(np.uint8).reshape(4, 4) * 16).astype(np.uint8))
  (library / "M.mdl").write_text(SIN_BODY.format(name="M", k=1.0))
  stage = new_stage(scene)
  bind(quad(stage, "/Q"), _shader(stage, "/Looks/M", "M.mdl", "M"))
  stage.Save()
  first, second = _images(scene, tmp_path / "cache"), _images(scene, tmp_path / "cache")
  assert "mdl.disk_cached" not in first[1].report.counts and second[1].report.counts["mdl.disk_cached"] == 1
  assert second[1].materials == first[1].materials
  np.testing.assert_array_equal(second[0][0], first[0][0])
  write_png(scene / "t.png", np.full((4, 4), 128, np.uint8))
  (scene / "M.mdl").write_text(SIN_BODY.format(name="M", k=5.0))
  third = _images(scene, tmp_path / "cache")
  assert "mdl.disk_cached" not in third[1].report.counts and not np.array_equal(third[0][0], first[0][0])
