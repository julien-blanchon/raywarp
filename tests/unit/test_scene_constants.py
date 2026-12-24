"""The constants of `performance.scene_compile` (`trace/optix/scene_constants.py`)."""

from __future__ import annotations

import dataclasses
import itertools

import pytest
import warp as wp

import raywarp as rw
from raywarp.core.trace.optix.device.thin_fast_programs import FastLaunchParams
from raywarp.core.trace.optix.device.thin_fast_rich_programs import RichLaunchParams
from raywarp.core.trace.optix.pixel_versions import all_versions
from raywarp.core.trace.optix.scene_constants import scene_constants
from raywarp.core.trace.optix.thin_optix import version_job


def _filled[P: (RichLaunchParams, FastLaunchParams)](p: P, *, lamps: int = 2, instances: int = 5) -> P:
  p.geo.instance_pos = wp.zeros((4, instances), dtype=wp.vec3, device="cpu")
  p.lit.nlight = lamps
  return p


@pytest.mark.parametrize("kind", [RichLaunchParams, FastLaunchParams])
def test_the_constants_are_those_of_the_scene_and_hold_no_address(kind) -> None:
  first, second = _filled(kind()), _filled(kind())
  assert first.geo.instance_pos.ptr != second.geo.instance_pos.ptr
  constants = scene_constants(first)
  assert constants == scene_constants(second)
  assert constants != scene_constants(_filled(kind(), lamps=3))
  assert constants != scene_constants(_filled(kind(), instances=6))


def test_a_switch_gives_other_constants_and_a_number_that_changes_live_does_not() -> None:
  p, live, switched = (_filled(RichLaunchParams()) for _ in range(3))
  live.geo.rt.shadow_samples, live.lit.nvisible, live.nunit, live.single_cam_w = 5, 1, 3, 64
  assert scene_constants(p) == scene_constants(live)
  switched.out.bits = 1
  assert scene_constants(p) != scene_constants(switched)


def test_the_compile_gets_the_constants_beside_what_the_version_handles() -> None:
  p = _filled(RichLaunchParams())
  shared = all_versions(89)[0]
  own = dataclasses.replace(shared, constants=scene_constants(p))
  (_, a), (_, b) = version_job(shared), version_job(own)
  assert b == dataclasses.replace(a, bound=a.bound + own.constants)
  parts = sorted((start, start + len(value) // 2) for start, value in b.bound)
  assert all(end <= start for (_, end), (start, _) in itertools.pairwise(parts)), "two constants for one byte"
  assert all(start % 4 == 0 and end % 4 == 0 for start, end in parts)


def test_a_compile_is_announced_once(capsys) -> None:
  p = _filled(RichLaunchParams(), lamps=7)
  scene_constants(p)
  scene_constants(p)
  assert capsys.readouterr().err.count("performance.scene_compile compiles the pixel programs for this scene") == 1


def test_the_software_traversal_refuses_the_setting(scene) -> None:
  xml = '<mujoco><worldbody><geom size="1"/><camera pos="0 -3 0" xyaxes="1 0 0 0 0 1"/></worldbody></mujoco>'
  performance = rw.settings.Performance(traversal="software", scene_compile=True)
  with pytest.raises(ValueError, match="scene_compile=True compiles programs for OptiX"):
    scene(xml, cam_res=(8, 8), performance=performance)
