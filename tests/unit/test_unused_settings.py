"""A setting that nothing reads is refused, not ignored (`RenderSettings.check`)."""

from __future__ import annotations

import pytest

import raywarp as rw
from raywarp.core.pipeline.stages.decals import check_decal_outputs
from raywarp.settings.outputs import DepthOutput
from raywarp.settings.presets import PRESETS

_OUTPUTS = {"outputs.depth": DepthOutput()}

# (settings nothing reads, what turns their effect on).
_UNUSED: list[tuple[dict[str, object], dict[str, object]]] = [
  ({"exposure.ev100": 10.0}, {"exposure.mode": "manual"}),
  ({"exposure.mode": "manual", "exposure.key": 0.3}, {"exposure.mode": "auto"}),
  ({"exposure.frame_time": 0.1}, {"exposure.adaptation": "continuous"}),
  ({"post.dof_focus_distance": 1.0}, {"post.dof_aperture": 0.01}),
  ({"post.bloom_threshold": 1.0}, {"post.bloom_strength": 0.1}),
  ({"post.bloom_knee": 0.5}, {"post.bloom_strength": 0.1}),
  ({"sensor.read_noise": 5.0}, {"sensor.noise": True}),
  ({"sensor.full_well": 900.0}, {"sensor.noise": True}),
  ({"sensor.baseline": 0.1}, {**_OUTPUTS, "sensor.depth": "stereo"}),
  ({"sensor.range_noise": (0.0, 0.0, 0.1)}, {**_OUTPUTS, "sensor.depth": "range"}),
  ({"sensor.dropout": 0.1}, {**_OUTPUTS, "sensor.depth": "range"}),
  ({"sensor.ray_rolling_shutter": True}, {"outputs.motion": rw.settings.MotionOutput(), "sensor.rolling_shutter": 0.5}),
  ({**_OUTPUTS, "sensor.depth": "range", "sensor.edge_threshold": 0.2}, {"sensor.edge_dropout": 0.5}),
  ({"atmosphere.start": 5.0}, {"atmosphere.end": 9.0}),
  ({"atmosphere.haze": 0.1, "atmosphere.start": 5.0}, {"atmosphere.end": 9.0}),
  ({"atmosphere.height_falloff": 0.1}, {"atmosphere.haze": 0.1}),
  ({"atmosphere.base_height": 1.0}, {"atmosphere.haze": 0.1}),
]


@pytest.mark.parametrize(("unused", "on"), _UNUSED, ids=[list(unused)[-1] for unused, _ in _UNUSED])
def test_a_setting_nothing_reads_is_refused(unused: dict[str, object], on: dict[str, object]) -> None:
  """It names the setting and what it needs; with the effect on it is taken."""
  settings = rw.RenderSettings().replace(unused)
  with pytest.raises(ValueError, match=rf"{list(unused)[-1]}=.* does nothing without"):
    settings.check()
  settings.replace(on).check()


@pytest.mark.parametrize("many", [{"shadows.samples": 8}, {"aa.mode": "none", "aa.spp": 2}], ids=["samples", "spp"])
def test_the_penumbra_filter_refuses_samples_it_does_not_filter(many: dict[str, object]) -> None:
  """It ran on 1 or 2 shadow rays of one sample per pixel and was dropped without a word on more;
  with the shadows off there is nothing to filter."""
  settings = rw.RenderSettings().replace(rw.QUALITY).replace(many)
  with pytest.raises(ValueError, match=r'shadows\.filter="penumbra" filters 1 or 2.*filter="off" to keep.*samples to 1 or 2'):
    settings.check()
  settings.replace({"shadows.filter": "off"}).check()
  rw.RenderSettings().replace(rw.QUALITY).replace({"shadows.enabled": False}).check()


def test_a_fog_that_ends_before_it_starts_is_refused() -> None:
  """It drew no fog; declared per world, the table has the distances."""
  settings = rw.RenderSettings().replace({"atmosphere.start": 9.0, "atmosphere.end": 5.0})
  with pytest.raises(ValueError, match=r"atmosphere\.end > atmosphere\.start"):
    settings.check()
  settings.check(frozenset({"fog.range"}))


@pytest.mark.parametrize(("name", "limit"), [("shadows.samples", 256), ("gi.rays", 16384)])
def test_ray_counts_have_an_upper_limit(name: str, limit: int) -> None:
  """A typing error of some zeros ran until the memory or the driver's patience ended."""
  rw.RenderSettings().replace({name: limit})
  with pytest.raises(ValueError, match=name):
    rw.RenderSettings().replace({name: limit + 1})


def test_a_declared_field_reads_its_settings() -> None:
  """The settings are the first values of a per-world table: declaring it uses them."""
  settings = rw.RenderSettings().replace({"sensor.read_noise": 5.0})
  settings.check(frozenset({"sensor.noise"}))


def test_a_traced_rolling_shutter_has_no_pixel_centre_geometry() -> None:
  """TAA's pixel-centre geometry ray has one camera pose: depth beside a traced rolling shutter is
  refused with TAA, and traced per row without it."""
  sensor = rw.settings.Sensor(rolling_shutter=0.5, ray_rolling_shutter=True)
  settings = rw.RenderSettings(sensor=sensor, outputs=rw.Outputs.of("rgb", "motion", "depth"))
  with pytest.raises(ValueError, match="ray_rolling_shutter"):
    settings.replace({"aa.mode": "taa"}).check()
  settings.replace({"aa.mode": "none"}).check()
  settings.replace(outputs=rw.Outputs.of("rgb", "motion")).check()


def test_decals_refuse_a_roughness_they_cannot_write() -> None:
  """A decal's roughness was dropped without a word from a float16 output, and beside TAA."""
  roughness = rw.RenderSettings().replace({"aa.mode": "none"}).replace(outputs=rw.Outputs.of("rgb", "roughness"))
  check_decal_outputs(roughness)
  with pytest.raises(ValueError, match="roughness"):
    check_decal_outputs(roughness.replace({"aa.mode": "taa"}))
  with pytest.raises(ValueError, match="float32"):
    check_decal_outputs(roughness.replace(outputs=rw.Outputs.of("rgb", roughness=rw.settings.FloatOutput(dtype="float16"))))


@pytest.mark.parametrize("preset", PRESETS)
def test_presets_have_no_unused_setting(preset: str) -> None:
  """Every preset passes."""
  rw.RenderSettings().replace(PRESETS[preset]).check()


def test_a_grading_value_grades() -> None:
  """A grading value turns the grading on by itself; the defaults leave it off."""
  assert not rw.settings.Grading().on
  assert not rw.settings.Grading(lut="warm").on
  assert rw.settings.Grading(gain=(1.0, 1.1, 1.0)).on
  manual = rw.RenderSettings().replace(rw.FAST).replace({"exposure.mode": "manual", "surfaces.shading": "unlit"})
  assert not manual.deferred_display()
  assert manual.replace({"grading.saturation": 0.5}).deferred_display()
