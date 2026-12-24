"""Which version of a pixel program a scene runs (`trace/optix/pixel_versions.py`)."""

from __future__ import annotations

import functools
import itertools
import random

import pytest

from raywarp.core.trace.optix.device.thin_fast_rich_programs import (
  EVERYTHING,
  RICH_CAM_BUNDLE,
  RICH_GLASS,
  RICH_REFL,
  RICH_SHADOW,
  Kinds,
  RichLaunchParams,
)
from raywarp.core.trace.optix.pixel_versions import (
  FEATURES,
  VERSIONS,
  all_versions,
  rich_version,
  used_features,
  used_kinds,
)
from raywarp.core.trace.optix.thin_optix import version_job


def _bits(kinds: Kinds) -> list[Kinds]:
  """`kinds` as one set for each of its bits."""
  return [Kinds(**{word: 1 << b}) for word, bits in kinds._asdict().items() for b in range(32) if bits >> b & 1]


def _both(a: Kinds, b: Kinds) -> Kinds:
  return Kinds(*(x | y for x, y in zip(a, b, strict=True)))


def test_a_bit_is_in_one_feature() -> None:
  bits = [bit for feature in FEATURES.values() for bit in _bits(feature)]
  assert len(bits) == len(set(bits))


@pytest.mark.parametrize("program", VERSIONS)
def test_the_versions_are_known_features_and_the_last_holds_everything(program: str) -> None:
  versions = VERSIONS[program]
  assert all(held <= FEATURES.keys() for held in versions)
  assert versions[-1] == FEATURES.keys()
  assert len(set(versions)) == len(versions)
  assert not any(later < earlier for earlier, later in itertools.combinations(versions, 2)), "a smaller one comes later"


@pytest.mark.parametrize("arch", [0, 89, 120])
@pytest.mark.parametrize("program", VERSIONS)
def test_every_scene_gets_a_listed_version_that_handles_all_it_uses(program: str, arch: int) -> None:
  """Each feature alone, each two and each three together, every bit of a feature standing for it
  once, beside every bit that is in no feature."""
  listed = set(all_versions(arch))
  always = functools.reduce(Kinds.without, FEATURES.values(), EVERYTHING)
  bits = {name: _bits(feature) for name, feature in FEATURES.items()}
  for n in range(4):
    for turn, names in enumerate(itertools.combinations(FEATURES, n)):
      used = functools.reduce(_both, (bits[name][turn % len(bits[name])] for name in names), always)
      version = rich_version(program, used, arch=arch)
      assert version in listed
      assert not used.without(version.handled)


@pytest.mark.parametrize("program", VERSIONS)
def test_a_version_handles_nothing_of_the_features_it_does_not_hold(program: str) -> None:
  """In every word, the three counts included: a scene with none of them must not pay for them."""
  for held, version in zip(VERSIONS[program], (v for v in all_versions(120) if v.program == program), strict=True):
    for name, feature in FEATURES.items():
      handled = Kinds(*(a & b for a, b in zip(feature, version.handled, strict=True)))
      assert handled == (feature if name in held else Kinds())


def test_a_plain_scene_runs_programs_without_the_limits_of_lamps() -> None:
  plain = Kinds()
  for program in (RICH_REFL, RICH_GLASS):
    handled = rich_version(program, plain, arch=120).handled
    assert (handled.casters, handled.ranked, handled.camera) == (0, 0, 0)
  shadow = rich_version(RICH_SHADOW, plain, arch=120).handled
  assert (shadow.casters, shadow.filtered) == (0, 0)


def _params(seed: int) -> RichLaunchParams:
  """Launch parameters with any value in every word a scene, a camera or a setting can change."""
  rng = random.Random(seed)
  p = RichLaunchParams()
  for word in (
    "geo.bits",
    "geo.cut.bits",
    "geo.bits2",
    "geo.rt.flags",
    "lit.bits",
    "env.bits",
    "env.params.rt.flags",
    "out.bits",
  ):
    *path, name = word.split(".")
    owner = functools.reduce(getattr, path, p)
    setattr(owner, name, rng.getrandbits(32) & rng.getrandbits(32) & rng.getrandbits(32) & 0x7FFFFFFF)
  p.trace_flags = rng.getrandbits(31) & rng.getrandbits(31) & rng.getrandbits(31)
  p.cam_model = seed % (RICH_CAM_BUNDLE + 1)
  p.spp, p.soft_filter, p.env.params.skip_display = rng.randrange(5), rng.randrange(9), rng.randrange(3)
  p.env.params.max_layers, p.geo.rt.light_cap, p.geo.rt.budget = rng.randrange(9), rng.randrange(65), rng.randrange(65)
  p.geo.rt.hit_light_cap = rng.randrange(65)
  return p


@pytest.mark.parametrize("program", VERSIONS)
def test_no_value_of_the_launch_parameters_leaves_the_list(program: str) -> None:
  """Whatever a scene, a camera model, a setting or a change while running stores there."""
  listed = {version_job(version) for version in all_versions(120)}
  for seed in range(500):
    used = used_kinds(_params(seed))
    version = rich_version(program, used, arch=120)
    assert version_job(version) in listed
    assert not used.without(version.handled)


def test_the_locked_exposure_and_the_samples_are_no_feature() -> None:
  p = _params(1)
  before = used_features(used_kinds(p))
  p.env.params.skip_display, p.spp, p.lit.nlight = 2, 4, 40
  assert used_features(used_kinds(p)) == before
