"""Targeted regression tests for P0/P1/PTX hardening across `raywarp/core/shade/`,
`raywarp/core/pipeline/derive/`, `raywarp/core/pipeline/worlds/`, and `pipeline/baked.py`.
"""

from __future__ import annotations

import pathlib
import tempfile

import numpy as np
import pytest
import warp as wp
import warp._src.build as wp_build
from warp._src.context import ModuleBuilder

import raywarp as rw
from raywarp.core.pipeline.derive import fields as derive_fields
from raywarp.core.shade.environment import ibl as ibl_lib
from raywarp.core.shade.materials import material, texture

# ---------------------------------------------------------------------------
# 1. Direct hardware texture wrappers: CPU execution + sm_86 PTX 0 vprintf
# ---------------------------------------------------------------------------


@wp.kernel
def _sample_all_tex(
  t2: wp.Texture2D,
  t2_2: wp.Texture2D,
  t2_1: wp.Texture2D,
  t3: wp.Texture3D,
  out: wp.array1d[wp.vec4],
):
  a = texture.tex2d_lod_f4(t2, 0.5, 0.5, 0.0)
  b = texture.tex2d_f4(t2, 0.5, 0.5)
  c = texture.tex2d_f2(t2_2, 0.5, 0.5)
  d = texture.tex2d_f1(t2_1, 0.5, 0.5)
  e = texture.tex3d_f4(t3, 0.5, 0.5, 0.5)
  out[0] = a + b + wp.vec4(c[0], c[1], d, 0.0) + e


def test_direct_tex_wrappers_cpu_and_sm86_ptx_zero_vprintf() -> None:
  """`tex2d_lod_f4`/`tex2d_f4`/`tex2d_f2`/`tex2d_f1`/`tex3d_f4` match values on CPU and emit 0
  `vprintf` calls in NVRTC `sm_86` PTX."""
  dev = wp.get_device("cpu")
  t2 = wp.Texture2D(np.full((4, 4, 4), 0.25, np.float32), device=dev)
  t2_2 = wp.Texture2D(np.full((4, 4, 2), 0.5, np.float32), device=dev)
  t2_1 = wp.Texture2D(np.full((4, 4), 0.75, np.float32), device=dev)
  t3 = wp.Texture3D(np.full((4, 4, 4, 4), 0.1, np.float32), device=dev)
  out = wp.zeros(1, dtype=wp.vec4, device=dev)
  wp.launch(_sample_all_tex, dim=1, inputs=[t2, t2_2, t2_1, t3], outputs=[out], device=dev)
  np.testing.assert_allclose(out.numpy()[0], [1.1, 1.1, 1.35, 0.6], atol=1e-5)

  mod = _sample_all_tex.module
  opts = mod.resolve_options(wp.config, block_dim=256) | {"output_arch": 86, "block_dim": 256}
  builder = ModuleBuilder(mod, opts)
  cu_src = builder.codegen("cuda")
  with tempfile.TemporaryDirectory() as td:
    cu_path = pathlib.Path(td) / "tex_direct.cu"
    ptx_path = pathlib.Path(td) / "tex_direct.ptx"
    cu_path.write_text(cu_src)
    wp_build.build_cuda(
      str(cu_path),
      86,
      str(ptx_path),
      verify_fp=False,
      fast_math=True,
      fuse_fp=True,
      pch_dir=None,
      use_precompiled_headers=False,
    )
    ptx = ptx_path.read_text()
  assert ptx.count("vprintf") == 0
  assert "tex.level.2d" in ptx
  assert "tex.3d" in ptx


# ---------------------------------------------------------------------------
# 4. OpenPBR coat darkening with coat_ior=0.5 & white coat fast-path
# ---------------------------------------------------------------------------


def test_openpbr_coat_darkening_sub_unit_ior_and_white_transmittance() -> None:
  """`coat_ior=0.5` produces finite, bounded `coat_darkening` with no NaN/blowup, and white
  `coat_color` short-circuits `coat_transmittance` to `(1, 1, 1)`."""
  dev = wp.get_device("cpu")
  dfg = ibl_lib.dfg_texture(dev)
  shading_lobes = material.make_shading_lobes(
    clearcoat=True,
    specular_layers=False,
    specular_weight=False,
    diffuse_roughness=False,
    coat_layer=True,
  )

  @wp.kernel
  def _check_coat(
    dfg_lut: wp.Texture2D,
    out_dark: wp.array1d[wp.vec3],
    out_trans: wp.array1d[wp.vec3],
  ):
    s = material.Surface()
    s.bits = wp.static(1 << 16 | 1 << 17)
    s.base_color = wp.vec3(0.8, 0.2, 0.1)
    s.perceptual_roughness = 0.5
    s.reflectance = 0.5
    s.clearcoat = 1.0
    s.clearcoat_roughness = 0.1
    s.coat_openpbr = True
    s.coat_ior = 0.5
    s.coat_darkening = 1.0
    s.coat_color = wp.vec3(1.0, 1.0, 1.0)
    s.coat_nov = 0.7
    s.coat_normal = wp.vec3(0.0, 0.0, 1.0)
    lobes = shading_lobes(dfg_lut, s, 0.7)
    out_dark[0] = lobes.coat_darkening
    out_trans[0] = material.coat_transmittance(wp.vec3(1.0, 1.0, 1.0), 1.5, 0.5, 0.7)

  dark = wp.zeros(1, dtype=wp.vec3, device=dev)
  trans = wp.zeros(1, dtype=wp.vec3, device=dev)
  wp.launch(_check_coat, dim=1, inputs=[dfg], outputs=[dark, trans], device=dev)
  d = dark.numpy()[0]
  assert np.all(np.isfinite(d)) and np.all(d > 0.0) and np.all(d <= 1.01), d
  np.testing.assert_array_equal(trans.numpy()[0], [1.0, 1.0, 1.0])


# ---------------------------------------------------------------------------
# 7. Worlds validation: negative fog.range & per-world instance.material=999
# ---------------------------------------------------------------------------


def test_validation_catches_negative_fog_range_and_per_world_bad_material_id() -> None:
  """Validation catches negative `fog.range` and out-of-range `instance.material` (999 and -2) in
  world 1 even when `instance.pos` is static (1-row)."""
  b = rw.SceneBuilder()
  m0 = b.add_material(rw.Material(base_color=(0.5, 0.5, 0.5)))
  b.add_instance("box", material=m0, size=(0.5, 0.5, 0.5), xform=np.eye(4, dtype=np.float32))
  b.add_light(rw.Light.sun((0.0, 0.0, -1.0), illuminance=2.0))
  gpu = rw.upload(b.build(), device="cpu")
  cam = rw.CameraSpec(fovy=45.0)
  pose = wp.transform(wp.vec3(0.0, 0.0, 2.0), wp.quat_identity())

  # Negative fog.range in world 1 raises on next validated frame.
  with rw.Renderer(
    gpu,
    nworld=2,
    cameras=[cam],
    resolution=(8, 8),
    per_world=rw.PerWorld(env=["fog.range"]),
  ) as r:
    r.camera_pose.assign([[pose], [pose]])
    r.per_world["fog.range"].assign(np.array([[0.0, 10.0, 0.0], [0.0, 10.0, -0.5]], dtype=np.float32))
    r.render()
    with pytest.raises(ValueError, match=r"fog\.range"):
      r.render()

  # Out-of-range per-world instance.material=999 and -2 in world 1 (with 1-row static poses!).
  for bad_id in (999, -2):
    with rw.Renderer(
      gpu,
      nworld=2,
      cameras=[cam],
      resolution=(8, 8),
      per_world=rw.PerWorld(material=["instance.material"]),
    ) as r:
      r.camera_pose.assign([[pose], [pose]])
      r.per_world["instance.material"].assign(np.array([[0], [bad_id]], dtype=np.int32))
      r.render()
      with pytest.raises(ValueError, match=r"instance\.material"):
        r.render()

  assert derive_fields.DERIVED_SLOTS["material.coat_eta"] == "material.coat_ior"
