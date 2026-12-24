# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Targeted unit tests for Wave-4 Lane A core fixes and compile-time slashing."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest
import warp as wp

import raywarp as rw
from raywarp.core.shade.gi import kernels as gi_kernels
from raywarp.core.trace.optix import ptx, thin_optix
from raywarp.core.trace.optix.device import params as optix_params
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs
from raywarp.scene import Camera, InstanceKind, Light, Material, SceneBuilder

CPU = "cpu"


def _tx(pos: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> np.ndarray:
  m = np.eye(4, dtype=np.float32)[:3]
  m[:, 3] = pos
  return m


def _simple_scene() -> rw.scene.Scene:
  b = SceneBuilder()
  m = b.add_material(Material(base_color=(0.7, 0.7, 0.7), specular_roughness=0.6))
  b.add_instance(InstanceKind.PLANE, xform=_tx(), size=(10.0, 10.0, 0.1), material=m)
  b.add_light(Light.sun((0.3, -0.4, -1.0), illuminance=5.0))
  b.add_camera("main", Camera(xform=_tx((0.0, -3.0, 1.5)), focal_length=24.0))
  return b.build()


# ---------------------------------------------------------------------------
# 1. P0 — Multi-chunk `p.offset` preservation in `store_words` (>16.7M threads)
# ---------------------------------------------------------------------------


def test_store_words_preserves_nonzero_base_offset_for_worlds_64_to_128() -> None:
  """`store_words` must preserve incoming base `p.offset` when `chunk == 0` AND add
  `base + i * chunk` across chunks so `render_inline_rich` >16.7M threads renders worlds 64..128."""
  base_offset = 64 * 512 * 512  # 16,777,216 (first pixel of world 64 at 512x512)
  rp = thin_fast_rich_programs.RichLaunchParams()
  rp.offset = wp.int64(base_offset)
  words, nword, offset_word = optix_params.store_inputs(rp)

  with wp.ScopedDevice(CPU):
    # Single-chunk (`chunk == 0`): incoming `base_offset` MUST be preserved (was clobbered to 0).
    dst1 = wp.zeros((1, nword), dtype=wp.uint32, device=CPU)
    wp.launch(
      optix_params.store_words,
      dim=(1, nword),
      inputs=[words, nword, offset_word, wp.int64(0)],
      outputs=[dst1],
      device=CPU,
    )
    out1 = dst1.numpy()[0]
    got_single = int(out1[offset_word]) | (int(out1[offset_word + 1]) << 32)
    assert got_single == base_offset, f"store_words clobbered base offset: {got_single} != {base_offset}"

    # Multi-chunk (`chunk == 4_194_304`): chunks get `base + i * chunk`, covering worlds 64..128!
    chunk = 4_194_304
    nchunks = 4
    dst4 = wp.zeros((nchunks, nword), dtype=wp.uint32, device=CPU)
    wp.launch(
      optix_params.store_words,
      dim=(nchunks, nword),
      inputs=[words, nword, offset_word, wp.int64(chunk)],
      outputs=[dst4],
      device=CPU,
    )
    out4 = dst4.numpy()
    for c in range(nchunks):
      got = int(out4[c, offset_word]) | (int(out4[c, offset_word + 1]) << 32)
      assert got == base_offset + c * chunk
      first_world = got // (512 * 512)
      last_world = (got + chunk - 1) // (512 * 512)
      assert first_world == 64 + c * 16
      assert last_world == 64 + (c + 1) * 16 - 1


# ---------------------------------------------------------------------------
# 3. Compile-Time Slashing & ABI Ceilings
# ---------------------------------------------------------------------------


def test_params_abi_ceilings() -> None:
  """`FastLaunchParams <= 7680 B`, `RichLaunchParams <= 7550 B <= 7680 B`."""
  assert thin_fast_programs.fast_params_size() <= 7680
  assert thin_fast_rich_programs.rich_params_size() <= 7550 <= 7680


def test_a_new_optix_tracer_compiles_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
  """The programs compile when a frame needs them, not in the constructor."""
  compiled: list[wp.Module] = []

  def record(module: wp.Module) -> bytes:
    compiled.append(module)
    return b""

  monkeypatch.setattr(ptx, "compile_ptx", record)
  thin_optix.OptixThinTracer(SimpleNamespace(), wp.get_device(CPU))  # type: ignore[arg-type]
  assert compiled == []


# ---------------------------------------------------------------------------
# 4. Issue B & P2s — DDGI Hysteresis, 3-Frame Shadow Compaction, K036 Parity
# ---------------------------------------------------------------------------


def test_ddgi_adaptive_hysteresis_softened_knee_and_floor() -> None:
  """Issue B: `_adaptive_ddgi_blend` stays at `h_max` (0.93) for `rel <= 0.45` and floors at
  `h_min = 0.35` for `rel >= 0.85` (eliminating bottom-wall 1-SPP GI flicker)."""

  # `rel = |new - old| / max(old, new)`: `new = 1 / (1 - target_rel)` achieves exact `target_rel`!
  @wp.kernel(enable_backward=False)
  def _eval_h(target_rels: wp.array1d[float], out: wp.array1d[float]):
    i = wp.tid()
    r = target_rels[i]
    prev = wp.vec4(1.0, 1.0, 1.0, 1.0)
    new_v = 1.0 / wp.max(1.0 - r, 1.0e-4)
    curr = wp.vec3(new_v, new_v, new_v)
    blended = gi_kernels._adaptive_ddgi_blend(prev, curr, 1.0, 0.93)
    diff = new_v - 1.0
    out[i] = wp.where(diff > 1.0e-5, 1.0 - (blended[0] - 1.0) / wp.max(diff, 1.0e-5), 0.93)

  rels_np = np.array([0.0, 0.30, 0.45, 0.65, 0.85, 0.95], dtype=np.float32)
  with wp.ScopedDevice(CPU):
    out = wp.empty(len(rels_np), dtype=float, device=CPU)
    wp.launch(_eval_h, dim=len(rels_np), inputs=[wp.array(rels_np, dtype=float, device=CPU)], outputs=[out], device=CPU)
    got = out.numpy()

  assert got[0] == pytest.approx(0.93, abs=1e-5)
  assert got[1] == pytest.approx(0.93, abs=1e-5)
  assert got[2] == pytest.approx(0.93, abs=1e-5)
  assert 0.35 < got[3] < 0.93
  assert got[4] == pytest.approx(0.35, abs=1e-5)
  assert got[5] == pytest.approx(0.35, abs=1e-5)


def test_soft_filter_edge_only() -> None:
  """Tangent plane-distance
  `filter_soft_shadows` modifies only shadow-edge pixels while skipping unanimous tiles."""
  assert not hasattr(thin_fast_rich_programs, "make_filter_soft_shadows_tiled")

  sc = _simple_scene()
  w, h = 48, 36
  nray = w * h
  rng = np.random.default_rng(42)

  oct_up = (31 & 63) | ((31 & 63) << 6)
  logz_d2 = int(round((np.log2(2.5) + 10.0) * (1023.0 / 24.0))) & 1023
  pen_code = round(1.8 * (255.0 / 4.0)) & 255
  meta = np.zeros(nray, dtype=np.uint32)
  soft = np.zeros(nray, dtype=np.uint32)
  unsh = np.full(nray, 0x78007C00, dtype=np.uint32)
  for y in range(h):
    for x in range(w):
      idx = y * w + x
      if x < 16:
        st = 1
      elif x > 18:
        st = 2
      else:
        st = 3 if (x + y) % 2 == 0 else (1 if x == 16 else 2)
      meta[idx] = oct_up | (logz_d2 << 12) | (pen_code << 22) | (st << 30)
      if st == 3:
        soft[idx] = 128 | (128 << 8) | (128 << 16)

  with wp.ScopedDevice(CPU):
    gpu = rw.upload(sc, device=CPU)
    cfg = rw.RenderSettings().replace(rw.FAST).replace(outputs=rw.Outputs.of("rgb", "hdr"))
    r1 = rw.Renderer(gpu, nworld=1, resolution=(w, h), settings=cfg)
    try:
      ctx1 = r1.context()
      hdr_init = rng.uniform(0.2, 0.8, size=(1, nray, 3)).astype(np.float32)
      r1.render(None)
      hdr1_buf = ctx1.buffers.flat["hdr"]
      wp.copy(hdr1_buf, wp.array(hdr_init.reshape(1, nray, 3), dtype=wp.vec3, device=CPU))

      cams1 = ctx1.camera_struct(r1.debug.frame(None))
      out1 = ctx1.buffers.struct(ctx1.output_tables())

      soft_w = wp.array(soft, dtype=wp.uint32, device=CPU)
      unsh_w = wp.array(unsh, dtype=wp.uint32, device=CPU)
      meta_w = wp.array(meta, dtype=wp.uint32, device=CPU)

      from raywarp.core.trace.optix import rich_post

      k_base = rich_post.make_filter_soft_shadows()
      wp.launch(
        k_base,
        dim=(1, (h + 3) // 4, (w + 7) // 8, 32),
        inputs=[cams1, soft_w, unsh_w, meta_w, -1, 0, w, h, nray, 1, 0, 0],
        outputs=[out1],
        device=CPU,
      )
      h1 = hdr1_buf.numpy()
      diff_init = np.abs(h1.reshape(h, w, 3) - hdr_init.reshape(h, w, 3))
      assert float(np.max(diff_init[:, 15:20])) > 1e-4, "Filter did not modify shadow edge pixels"
      assert float(np.max(diff_init[:, :10])) == 0.0, "Filter touched uniform-lit tile!"
      assert float(np.max(diff_init[:, 32:])) == 0.0, "Filter touched uniform-dark tile!"
    finally:
      r1.close()
