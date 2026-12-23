"""A caller's seed array is copied: the launch parameters hold the address of the renderer's own."""

from __future__ import annotations

import numpy as np
import warp as wp
from conftest import required

import raywarp as rw
from raywarp.core.trace.optix.device.thin_fast_rich_programs import AUX_SEED_PTR
from raywarp.core.trace.optix.wavefront import WavefrontRenderer


def test_a_seed_array_is_read_at_the_render_and_not_kept() -> None:
  """Renders with arrays of their own, freed after the call, equal the renders with those numbers,
  and the shared table of launch addresses never changes for them."""
  b = rw.SceneBuilder()
  mat = b.add_material(rw.Material(specular_roughness=1.0))
  b.add_instance("plane", size=(5.0, 5.0, 0.1), material=mat)
  b.add_instance("box", size=(0.5, 0.5, 0.5), xform=np.c_[np.eye(3), [0.0, 0.0, 1.5]], material=mat)
  b.add_light(rw.scene.Light.sphere(position=(1.0, 0.0, 4.0), radius=0.8, intensity=50.0))
  gpu = rw.upload(b.build(), device="cpu")
  settings = rw.RenderSettings().replace(rw.QUALITY).replace({"gi.enabled": False, "aa.mode": "none"})
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=60.0)], resolution=(32, 32), settings=settings) as r:
    r.camera_pose.assign(np.array([[[0, 0, 6, 0, 0, 0, 1]]], np.float32))
    images, addresses = {}, set()
    for seed in (3, 4):
      for value in (seed, wp.array([seed], dtype=wp.int32, device="cpu"), seed):
        got = required(r.render(seed=value).rgb).numpy().copy()
        np.testing.assert_array_equal(got, images.setdefault(seed, got))
        wavefront = getattr(r._backend, "_wavefront", None)
        assert isinstance(wavefront, WavefrontRenderer) and wavefront.pixels._rich_aux_key is not None
        addresses.add(wavefront.pixels._rich_aux_key[AUX_SEED_PTR])
    assert (images[3] != images[4]).any()
    assert addresses == {r._seed.ptr}
