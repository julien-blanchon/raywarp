"""The size of the launch parameters, and of the motion that only TAA reads."""

from __future__ import annotations

import warp as wp

import raywarp as rw
from raywarp.core.trace.optix.device import thin_fast_programs, thin_fast_rich_programs


def test_launch_params_within_limit_and_flags_disjoint() -> None:
  """OptiX reads up to 7,680 bytes fast; every flag has a bit of its own."""
  assert thin_fast_programs.fast_params_size() <= 7680
  assert thin_fast_rich_programs.rich_params_size() <= 7680
  # Every auxiliary entry has its own slot, and the table has no slot without one.
  entries = {n: v for n, v in vars(thin_fast_rich_programs).items() if n.startswith("AUX_") and n != "AUX_PTRS_LEN"}
  assert sorted(entries.values()) == list(range(thin_fast_rich_programs.AUX_PTRS_LEN))

  used_rich_bits = {
    thin_fast_rich_programs.RICH_VISIBLE_LIGHTS,
    thin_fast_rich_programs.RICH_TEXTURED,
    thin_fast_rich_programs.RICH_COATED,
    thin_fast_rich_programs.RICH_TAA_MOTION,
    thin_fast_rich_programs.RICH_CENTRED_FIRST,
    thin_fast_rich_programs.RICH_SOFT_SHADOWS,
    thin_fast_rich_programs.RICH_LIGHT_GRID,
    thin_fast_rich_programs.RICH_LIGHT_PANELS,
    thin_fast_rich_programs.RICH_LIGHT_CAP,
    thin_fast_rich_programs.RICH_ROLLING_SHUTTER,
    thin_fast_programs.FAST_UNIFORM_MULTICAM,
    thin_fast_programs.FAST_FLEX,
  }
  assert len(used_rich_bits) == 12


def test_only_the_motion_nobody_asked_for_is_half_as_large() -> None:
  b = rw.SceneBuilder()
  b.add_instance("sphere", size=(0.5, 0.0, 0.0), material=b.add_material(rw.Material()))
  scene = rw.upload(b.build(), "cpu")
  settings = rw.RenderSettings().replace(rw.BALANCED).replace({"gi.enabled": False, "performance.traversal": "software"})
  for outputs, dtype in ((rw.Outputs.of("rgb"), wp.vec2h), (rw.Outputs.of("rgb", "motion"), wp.vec2)):
    with rw.Renderer(
      scene, nworld=2, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(32, 32), settings=settings.replace(outputs=outputs)
    ) as r:
      motion = r._buffers.motion  # noqa: SLF001
      assert motion is not None and wp.types.types_equal(motion.dtype, dtype)
