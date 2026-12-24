"""`Renderer.explain()`: the cost class of every recipe and the reasons of "auto" choices, read
from the resolved Features."""

from __future__ import annotations

import numpy as np
import pytest
from conftest import MakeScene, recipe

import raywarp as rw
from raywarp.core.build.variants.explain import Explanation

XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1"/>
    <geom type="plane" size="2 2 0.1" rgba="0.5 0.5 0.5 1"/>
    <geom type="box" size="0.3 0.3 0.3" pos="0 0 0.3" rgba="1 0 0 1"/>
    <camera name="cam" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.9"/>
  </worldbody>
</mujoco>
"""

# Recipe (`conftest.recipe`) -> its cost class on a scene with one point light (no area light: the
# default's class comes from its reflection rays).
_COST = {
  "unlit_fast": "unlit",
  "fast": "direct",
  "balanced": "traced",
  "quality": "multi-sample",
  "reference": "multi-sample",
  "rtx_look": "traced",
}


def _explain(scene: MakeScene, settings: rw.RenderSettings) -> Explanation:
  s = scene(XML, cam_res=(8, 8))
  r = rw.Renderer(s.scene, nworld=1, cameras=[s.scene.cameras["cam"]], resolution=(8, 8), settings=settings)
  try:
    return r.explain()
  finally:
    r.close()


@pytest.mark.parametrize("name", list(_COST))
def test_every_recipe_has_its_cost_class(scene: MakeScene, name: str) -> None:
  e = _explain(scene, recipe(name).replace(gi={"enabled": False}))
  assert e.cost == _COST[name], str(e)
  assert e.cost_why and str(e).startswith(f"cost: {e.cost}")


def test_geometry_outputs_compile_no_shading(scene: MakeScene) -> None:
  e = _explain(scene, recipe("balanced").replace(outputs=rw.Outputs.of("depth", "seg"), gi={"enabled": False}))
  assert e.cost == "geometry" and e.row("shading").resolved == "off"


def test_auto_choices_say_why(scene: MakeScene) -> None:
  """The scene has no texture, no area light and one light: textures "auto" is off for that
  reason, the light grid stays off below 8 lights, the cap does not bind."""
  e = _explain(scene, recipe("balanced").replace(gi={"enabled": False}))
  textures = e.row("textures")
  assert textures.resolved == "off" and textures.why.startswith("not:")
  assert e.row("light grid").resolved == "off"
  assert e.row("lights").resolved == "1 exact"
  assert e.row("area lights").resolved == "off" and e.row("area lights").why == "no area light"
  assert e.row("shadows").resolved == "1 ray(s), every caster"
  assert e.row("display").resolved == "deferred"


def test_unlit_and_lightless_rows_name_their_cause(scene: MakeScene) -> None:
  """Unlit shading turns shadows and reflections off for that reason (the rows said "no light" and
  "no shaded output"); a lit scene without lights traces no shadow ray (the row said "on")."""
  e = _explain(scene, recipe("balanced").replace(surfaces={"shading": "unlit"}, gi={"enabled": False}))
  assert e.row("shadows").why == e.row("reflections").why == 'surfaces.shading="unlit"'
  dark = scene(XML.replace('<light pos="0 0 3" dir="0 0 -1"/>', ""), cam_res=(8, 8))
  r = rw.Renderer(dark.scene, nworld=1, cameras=[dark.scene.cameras["cam"]], resolution=(8, 8), settings=recipe("balanced"))
  try:
    row = r.explain().row("shadows")
  finally:
    r.close()
  assert (row.resolved, row.why) == ("off", "no light")


@pytest.mark.parametrize(
  ("nlight", "max_exact", "max_casters", "lights", "shadows"),
  [
    (4, 1, 1, "4 lights or fewer", "4 lights or fewer"),
    (6, 2, 8, "the rest diffusely", "not below lighting.max_exact=2"),
    (6, 8, 8, "not below the light count", "not below the light count"),
    (6, None, 2, "no cap", ""),
    (20, None, 2, "the point's grid cell", ""),
  ],
)
def test_a_cap_that_does_nothing_says_why(
  scene: MakeScene, nlight: int, max_exact: int | None, max_casters: int, lights: str, shadows: str
) -> None:
  """The caps do nothing with 4 lights or fewer (the rows blamed the light count), and the shadow
  cap does nothing at or above `lighting.max_exact`."""
  light = '<light pos="0 0 3" dir="0 0 -1"/>'
  s = scene(XML.replace(light, light * nlight), cam_res=(8, 8))
  settings = recipe("fast").replace({"gi.enabled": False, "lighting.max_exact": max_exact, "shadows.max_casters": max_casters})
  r = rw.Renderer(s.scene, nworld=1, cameras=[s.scene.cameras["cam"]], resolution=(8, 8), settings=settings)
  try:
    e = r.explain()
  finally:
    r.close()
  assert lights in e.row("lights").why
  assert shadows in e.row("shadows").why and bool(shadows) == bool(e.row("shadows").why)


def test_settings_of_an_effect_that_is_off_are_listed_as_unused(scene: MakeScene) -> None:
  """Switching an effect off keeps its settings, and they are listed; the values of the default and
  of the presets are not."""
  off = {"gi.enabled": False, "shadows.enabled": False, "reflections.enabled": False}
  assert "unused" not in {r.feature for r in _explain(scene, rw.RenderSettings().replace(rw.FAST).replace(off)).rows}
  assert "unused" not in {r.feature for r in _explain(scene, rw.RenderSettings().replace(rw.QUALITY).replace(off)).rows}
  changed = {
    "gi.rays": 96,
    "shadows.samples": 4,
    "reflections.max_roughness": 0.3,
    "surfaces.anisotropy": 16,
    "lighting.fill_color": (1.0, 0.5, 0.5),
  }
  rows = {
    r.setting: r.why
    for r in _explain(scene, rw.RenderSettings().replace(rw.BALANCED).replace({**off, **changed})).rows
    if r.feature == "unused"
  }
  assert rows == {
    "shadows.samples=4": "no shadow is traced",
    "reflections.max_roughness=0.3": "reflections are off",
    "gi.rays=96": "indirect light is off",
    "surfaces.anisotropy=16": "no texture is sampled",
    "lighting.fill_color=(1.0, 0.5, 0.5)": "lighting.fill is 0",
  }
  dark = _explain(
    scene,
    rw.RenderSettings()
    .replace(rw.FAST)
    .replace({"surfaces.shading": "unlit", "exposure.compensation": 1.0, "lighting.fill": 0.05}),
  )
  assert [(r.setting, r.why) for r in dark.rows if r.feature == "unused"] == [
    ("lighting.fill=0.05, exposure.compensation=1.0", "surfaces.shading is unlit")
  ]


def test_an_occlusion_or_background_setting_without_effect_is_listed(scene: MakeScene) -> None:
  """`multi_bounce_ao` works on the materials' occlusion maps, `background_color` where no map is
  the background."""
  changed = rw.RenderSettings().replace(
    {"gi.enabled": False, "lighting.multi_bounce_ao": False, "environment.background_color": (0.5, 0.0, 0.0)}
  )

  def unused(e: Explanation) -> list[tuple[str, str]]:
    return [(r.setting, r.why) for r in e.rows if r.feature == "unused"]

  assert unused(_explain(scene, changed)) == [("lighting.multi_bounce_ao=False", "no material has an occlusion map")]
  b = rw.scene.SceneBuilder()
  orm = b.add_texture(np.full((4, 4, 3), 128, np.uint8), colorspace="raw")
  material = rw.scene.Material().with_texture(rw.scene.Slot.OCCLUSION, rw.scene.TextureRef(orm))
  b.add_instance(rw.scene.InstanceKind.SPHERE, size=(0.5, 0.5, 0.5), material=b.add_material(material))
  b.add_environment(
    rw.scene.EnvironmentLight(texture=b.add_texture(np.ones((4, 8, 3), np.float32), colorspace="lin_rec709_scene"))
  )
  gpu = rw.upload(b.build(), device="cpu")
  with rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec(fovy=50.0)], resolution=(8, 8), settings=changed) as r:
    rows = unused(r.explain())
  assert rows == [("environment.background_color=(0.5, 0.0, 0.0)", "the environment map is the background")]


def test_image_effects_have_rows(scene: MakeScene) -> None:
  """TAA, the filters, the lens, the display transform and the sensor had no row: a frame without
  them looked the same in the table."""
  names = ("taa", "upscaling", "contact ao", "shadow filter", "fog", "depth of field", "bloom", "grading", "sensor")
  plain = _explain(scene, rw.RenderSettings().replace(rw.FAST).replace({"gi.enabled": False}))
  assert {plain.row(n).resolved for n in names} == {"off"} and plain.row("tone mapper").resolved == "pbr_neutral"
  every = {
    "gi.enabled": False,
    "aa.scale": 0.75,
    "atmosphere.haze": 0.1,
    "post.dof_aperture": 0.01,
    "grading.kelvin": 5000.0,
    "sensor.bits": 8,
  }
  full = _explain(scene, rw.RenderSettings().replace(rw.QUALITY).replace(every))
  assert {full.row(n).resolved for n in names} == {"on"} and full.row("tone mapper").resolved == "agx"
  assert full.row("sensor").setting == "sensor.bits=8"
  unlit = _explain(scene, rw.RenderSettings().replace(rw.QUALITY).replace({"gi.enabled": False, "surfaces.shading": "unlit"}))
  assert unlit.row("contact ao").why == unlit.row("shadow filter").why == 'surfaces.shading="unlit"'


def test_lit_outputs_beside_a_taa_image_are_named(scene: MakeScene) -> None:
  settings = rw.RenderSettings().replace(rw.BALANCED, outputs=rw.Outputs.of("rgb", "depth", "direct", "shadow"))
  row = _explain(scene, settings).row("taa")
  assert row.resolved == "on" and row.why.startswith("moves the ray of direct, shadow too: up to half a pixel off")
  for outputs in (rw.Outputs.of("rgb", "depth"), rw.Outputs.of("direct", "shadow")):
    assert "moves the ray" not in _explain(scene, settings.replace(outputs=outputs)).row("taa").why
  assert not _explain(scene, settings.replace({"aa.mode": "none"})).row("taa").why


def test_a_table_or_a_live_lut_turns_its_row_on(scene: MakeScene) -> None:
  """The fog and the grading of a per-world table, and the colour table of `set_lut`, are not in the
  settings."""
  s = scene(XML, cam_res=(8, 8))
  settings = rw.RenderSettings().replace({"gi.enabled": False, "grading.lut_strength": 0.5})
  r = rw.Renderer(
    s.scene,
    nworld=2,
    cameras=[s.scene.cameras["cam"]],
    resolution=(8, 8),
    settings=settings,
    per_world=rw.PerWorld(env=["fog.range", "sensor.vignette"]),
  )
  try:
    e = r.explain()
    assert e.row("fog").resolved == "on" and "per world" in e.row("fog").why
    assert e.row("sensor").why == "declared per world: vignette"
    assert e.row("grading").resolved == "off" and e.row("unused").setting == "grading.lut_strength=0.5"
    r.set_lut("warm")
    e = r.explain()
    assert e.row("grading").why == "a color table" and "unused" not in {row.feature for row in e.rows}
  finally:
    r.close()
