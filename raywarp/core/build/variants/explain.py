"""What a settings object resolves to on a scene (`Renderer.explain()`): every feature the
kernels run with the setting that asked for it and why it is on or off ("auto" choices, settings
the scene or the other settings make moot) and the frame's cost class.

It reads the resolved `Features` (`core/build/variants/resolve.py`): what it reports is what
runs, never a second derivation of the rules.
"""

from __future__ import annotations

import dataclasses
import fnmatch
from typing import Final, final

from raywarp._base.named import field_value
from raywarp.core.kernels.abi.features import SMALL_LIGHTS_MAX, Features, small_form
from raywarp.settings import RenderSettings, Sensor
from raywarp.settings.fields import REFLECTION_SHADOWS
from raywarp.settings.presets import chosen

_REFLECTION_SHADOW_NAMES: Final = {v: k for k, v in REFLECTION_SHADOWS.items()}
# Why `lighting.max_exact` and `shadows.max_casters` change nothing in a small scene.
_FEW_LIGHTS: Final = f"no cap applies with {SMALL_LIGHTS_MAX} lights or fewer: all are shaded in full and traced"
# The sensor settings that turn an effect on (the others give its amounts).
_SENSOR_SWITCHES: Final = (
  "rolling_shutter",
  "motion_blur",
  "vignette",
  "noise",
  "bits",
  "response",
  "aberration",
  "depth",
  "prnu_sigma",
  "dsnu_sigma",
  "bayer",
  "jpeg_quality",
)


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class Row:
  """One feature of an `Explanation`.

  Attributes:
    feature: what runs ("shadows", "gi", ...); "unused" for changed settings that nothing reads.
    setting: the setting(s) that ask for it, with their values.
    resolved: what runs ("off", "on", a mode or a count).
    why: the reason (the setting itself, the scene's data, or another setting that makes it
      moot); "" when the setting says it all.
  """

  feature: str
  setting: str
  resolved: str
  why: str = ""


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class Explanation:
  """What a Renderer's settings resolve to (`explain`; `str()` is a table).

  Attributes:
    cost: the cost class, cheapest first "geometry", "unlit", "direct", "traced" or "multi-sample"
      (`cost_class`).
    cost_why: the features that put the frame in that class.
    rows: every feature, in pipeline order.
  """

  cost: str
  cost_why: str
  rows: tuple[Row, ...]

  def row(self, feature: str) -> Row:
    """The row of `feature` (KeyError for an unknown one)."""
    for r in self.rows:
      if r.feature == feature:
        return r
    raise KeyError(feature)

  def __str__(self) -> str:
    """A plain-text table: the cost class, then one line per feature."""
    width = max(len(r.feature) for r in self.rows)
    lines = [f"cost: {self.cost} ({self.cost_why})"]
    for r in self.rows:
      why = f"  -- {r.why}" if r.why else ""
      lines.append(f"  {r.feature:<{width}}  {r.resolved:<12} [{r.setting}]{why}")
    return "\n".join(lines)


# The scene's constant ambient light where its environment maps light it.
_AMBIENT_REPLACED: Final = Row(
  feature="unused",
  setting="the scene's ambient light",
  resolved="ignored",
  why="the environment map is the ambient light; with environment.enabled=False this one is",
)


def explain(settings: RenderSettings, f: Features, *, declared: frozenset[str], lut: bool, ambient: bool) -> Explanation:
  """The explanation of `settings` resolved to `f` (`Renderer.features`); `declared`: the per-world
  fields, whose tables turn effects on too; `lut`: a colour table is set (also by `set_lut`);
  `ambient`: the scene has a constant ambient light."""
  cost, why = cost_class(f, settings)
  return Explanation(cost=cost, cost_why=why, rows=_rows(settings, f, declared=declared, lut=lut, ambient=ambient))


def cost_class(f: Features, settings: RenderSettings | None = None) -> tuple[str, str]:
  """(class, reason): "geometry" (no shaded output: no shading runs), "unlit" (base colors
  only), "multi-sample" (several samples per pixel or per shadowed light), "traced" (reflection
  rays or area-light shading), else "direct"."""
  if not f.any_rgb:
    return "geometry", "only geometry outputs: no shading"
  if f.unlit:
    return "unlit", 'surfaces.shading="unlit": base colors, no light'
  spp = settings.aa.spp if settings is not None else f.spp
  heavy = [n for n, on in (("aa.spp", spp > 1), ("shadows.samples", f.shadows and f.shadow_samples > 1)) if on]
  if heavy:
    return "multi-sample", " and ".join(f"{n} > 1" for n in heavy)
  medium = [n for n, on in (("reflection rays", f.glossy != 0), ("LTC area lights", f.area_lights)) if on]
  if medium:
    return "traced", " and ".join(medium)
  return "direct", "point lights, no reflection ray, one sample"


def _unused(s: RenderSettings, f: Features, *, lut: bool) -> tuple[Row, ...]:
  """One row per effect that is off while settings only it reads were changed: they do nothing
  now (`settings.presets.chosen`)."""
  unlit = "surfaces.shading is unlit"
  effects = (
    (f.unlit, unlit, ("exposure.*", "lighting.*")),
    (not f.shadows, unlit if f.unlit else "no shadow is traced", ("shadows.*",)),
    (not f.glossy, unlit if f.unlit else "reflections are off", ("reflections.*",)),
    (not f.gi, unlit if f.unlit else "indirect light is off", ("gi.*",)),
    (not f.transparency, "transparency is off", ("transparency.*",)),
    (not f.textures, "no texture is sampled", ("surfaces.anisotropy", "surfaces.foliage_mip_coverage")),
    (not f.culling and not f.unlit, "no light grid is built", ("lighting.light_grid_cell",)),
    (not f.fog, "no fog: atmosphere.end is not above start, and haze is 0", ("atmosphere.color",)),
    (s.lighting.fill == 0.0 and not f.unlit, "lighting.fill is 0", ("lighting.fill_color",)),
    (not lut, "no color table is set", ("grading.lut_*",)),
    (not f.orm_map and not f.unlit, "no material has an occlusion map", ("lighting.multi_bounce_ao",)),
    (f.env_background, "the environment map is the background", ("environment.background_color",)),
  )
  values = chosen(s)
  rows: list[Row] = []
  for off, why, patterns in effects:
    changed = [
      f"{name}={value!r}"
      for name, value in values.items()
      if off and any(fnmatch.fnmatchcase(name, p) for p in patterns) and not name.endswith(".enabled")
    ]
    if changed:
      rows.append(Row(feature="unused", setting=", ".join(changed), resolved="ignored", why=why))
  return tuple(rows)


def _rows(s: RenderSettings, f: Features, *, declared: frozenset[str], lut: bool, ambient: bool) -> tuple[Row, ...]:
  """Every feature's row (see `explain`)."""
  if not f.any_rgb:
    moot = "no shaded output: nothing is shaded"
    return (
      Row(feature="traversal", setting=f"performance.traversal={s.performance.traversal!r}", resolved=f.traversal),
      Row(feature="shading", setting=f"outputs={sorted(s.outputs.kinds)}", resolved="off", why=moot),
      _sensor(s, declared),
    )
  return (
    Row(feature="traversal", setting=f"performance.traversal={s.performance.traversal!r}", resolved=f.traversal),
    _auto("textures", "surfaces.textures", s.surfaces.textures, f.textures, "the scene binds a texture"),
    _auto("transparency", "transparency.enabled", s.transparency.enabled, f.transparency, "translucent data in the scene"),
    _lights(s, f),
    _auto("light grid", "lighting.light_grid", s.lighting.light_grid, f.culling, "17 lights or more"),
    _auto("headlight", "lighting.camera_light", s.lighting.camera_light, f.headlight, "the scene authors one"),
    _area_lights(s, f),
    _shadows(s, f),
    _auto("environment", "environment.enabled", s.environment.enabled, f.env_lit, "the scene has a lighting map"),
    _reflections(s, f),
    _gi(s, f),
    _sampling(s, f),
    *_image_effects(s, f, declared=declared, lut=lut),
    _sensor(s, declared),
    Row(
      feature="display",
      setting=f"exposure.mode={s.exposure.mode!r}",
      resolved="deferred" if s.deferred_display() else "in kernel",
      why="automatic exposure meters every image" if s.auto_exposure() else "",
    ),
    *_unused(s, f, lut=lut),
    *((_AMBIENT_REPLACED,) if ambient and f.env_lit else ()),
  )


def _image_effects(s: RenderSettings, f: Features, *, declared: frozenset[str], lut: bool) -> tuple[Row, ...]:
  """What is done to the shaded image: anti-aliasing, contact AO, the shadow filter, fog and the
  display transform."""
  post, fog, grading = s.post, s.atmosphere, s.grading
  no_color = "" if s.outputs.has_color else "no color output"
  no_light = 'surfaces.shading="unlit"' if f.unlit else no_color
  filtered = s.soft_shadow_filter() and f.shadows
  graded = any(name.startswith("grading.") for name in declared)
  display = s.outputs.rgb is not None or s.outputs.luminance is not None
  lit = ", ".join(k for k in ("direct", "indirect", "shadow") if k in s.outputs.kinds)
  moved = f"moves the ray of {lit} too: up to half a pixel off the other outputs, not averaged" if lit else ""
  return (
    _asked("taa", f"aa.mode={s.aa.mode!r}", asked=s.aa.mode == "taa", on=s.taa_enabled(), off_why=no_color, on_why=moved),
    Row(
      feature="upscaling",
      setting=f"aa.scale={s.aa.scale!r}",
      resolved="on" if s.upscales() else "off",
      why=no_color if s.aa.scale < 1.0 and not s.upscales() else "",
    ),
    _asked(
      "contact ao",
      f"lighting.contact_ao={s.lighting.contact_ao!r}",
      asked=s.lighting.contact_ao > 0.0,
      on=s.contact_ao() > 0.0,
      off_why=no_light,
      on_why="under moving objects only",
    ),
    _asked(
      "shadow filter",
      f"shadows.filter={s.shadows.filter!r}",
      asked=s.shadows.filter == "penumbra",
      on=filtered,
      off_why=no_light or "no shadow is traced",
    ),
    _asked(
      "fog",
      f"atmosphere.start={fog.start!r}, end={fog.end!r}, haze={fog.haze!r}",
      asked=fog.fog,
      on=f.fog,
      off_why=no_color,
      on_why="" if fog.fog else 'declared per world ("fog.range")',
    ),
    _asked(
      "depth of field", f"post.dof_aperture={post.dof_aperture!r}", asked=post.dof_aperture > 0.0, on=post.dof_aperture > 0.0
    ),
    _asked(
      "bloom",
      f"post.bloom_strength={post.bloom_strength!r}",
      asked=post.bloom_strength > 0.0,
      on=post.bloom_strength > 0.0 and s.outputs.has_color,
      off_why=no_color,
    ),
    _asked(
      "grading",
      f"grading.lut={grading.lut!r}",
      asked=grading.on or lut,
      on=(grading.on or lut or graded) and s.outputs.has_color,
      off_why=no_color,
      on_why="" if grading.on else "a color table" if lut else "declared per world",
    ),
    Row(
      feature="tone mapper",
      setting=f"post.tone_mapper={post.tone_mapper!r}",
      resolved=post.tone_mapper if display else "off",
      why="" if display else "no rgb or luminance output",
    ),
  )


def _asked(feature: str, setting: str, *, asked: bool, on: bool, off_why: str = "", on_why: str = "") -> Row:
  """The row of an effect that is on or off; `off_why`: why one that was `asked` for is off."""
  return Row(feature=feature, setting=setting, resolved="on" if on else "off", why=on_why if on else off_why if asked else "")


def _sensor(s: RenderSettings, declared: frozenset[str]) -> Row:
  """The sensor effects that run."""
  names = {
    name: field_value(s.sensor, name) for name in _SENSOR_SWITCHES if field_value(s.sensor, name) != field_value(Sensor(), name)
  }
  per_world = sorted(name.removeprefix("sensor.") for name in declared if name.startswith("sensor."))
  return Row(
    feature="sensor",
    setting=", ".join(f"sensor.{name}={value!r}" for name, value in names.items()) or "sensor",
    resolved="on" if names or per_world else "off",
    why=f"declared per world: {', '.join(per_world)}" if per_world else "",
  )


def _auto(feature: str, name: str, value: object, on: bool, reason: str) -> Row:
  """The row of a True / False / "auto" setting resolved to `on`."""
  why = (reason if on else f"not: {reason}") if value == "auto" else ""
  if value is True and not on:
    why = "nothing in the scene uses it"
  return Row(feature=feature, setting=f"{name}={value!r}", resolved="on" if on else "off", why=why)


def _lights(s: RenderSettings, f: Features) -> Row:
  """The light loop: the light count and the per-point cap."""
  setting = f"lighting.max_exact={s.lighting.max_exact!r}"
  if not f.nlight:
    return Row(feature="lights", setting=setting, resolved="0", why="the scene has no light")
  if f.light_cap:
    return Row(feature="lights", setting=setting, resolved=f"{f.light_cap} of {f.nlight} exact", why="the rest diffusely")
  if s.lighting.max_exact is None:
    why = "no cap: every light of the point's grid cell, the far ones diffusely" if f.culling else "no cap"
  else:
    why = _FEW_LIGHTS if small_form(f.light_forms) else "the cap is not below the light count"
  return Row(feature="lights", setting=setting, resolved=f"{f.nlight} exact", why=why)


def _area_lights(s: RenderSettings, f: Features) -> Row:
  """LTC area lights: asked for, and present in the scene."""
  setting = f"lighting.area_lights={s.lighting.area_lights!r}"
  if s.lighting.area_lights == "point":
    return Row(feature="area lights", setting=setting, resolved="point form")
  return Row(
    feature="area lights",
    setting=setting,
    resolved="ltc" if f.area_lights else "off",
    why="" if f.area_lights else "no area light",
  )


def _shadows(s: RenderSettings, f: Features) -> Row:
  """Shadow rays: on, the caster budget, the samples and their targets."""
  sh = s.shadows
  setting = f"shadows.enabled={sh.enabled}, samples={sh.samples}, max_casters={sh.max_casters!r}"
  if not f.shadows or not f.nlight:
    return Row(feature="shadows", setting=setting, resolved="off", why="" if not sh.enabled else _no_light(f))
  parts = [f"{f.shadow_samples} ray(s)"]
  parts.append(f"{f.budget} casters" if f.budget else "every caster")
  targets = "fixed light targets (per frame)" if f.area_lights or f.sun_disc else ""
  why = _no_budget(f) if sh.max_casters is not None and not f.budget else ""
  return Row(feature="shadows", setting=setting, resolved=", ".join(parts), why="; ".join(w for w in (targets, why) if w))


def _no_budget(f: Features) -> str:
  """Why `shadows.max_casters` leaves no light of a shadowed build out."""
  if small_form(f.light_forms):
    return _FEW_LIGHTS
  if f.light_cap:
    return f"max_casters is not below lighting.max_exact={f.light_cap}: only the lights shaded in full trace shadows"
  return "max_casters is not below the light count"


def _no_light(f: Features) -> str:
  """Why a lit build traces no shadow ray: unlit shading, or a scene without lights."""
  return 'surfaces.shading="unlit"' if f.unlit else "no light"


def _reflections(s: RenderSettings, f: Features) -> Row:
  """Traced reflections and their shadows."""
  r = s.reflections
  setting = f"reflections.enabled={r.enabled}"
  if not f.glossy:
    why = "" if not r.enabled else 'surfaces.shading="unlit"' if s.surfaces.shading == "unlit" else "no shaded output"
    return Row(feature="reflections", setting=setting, resolved="off", why=why)
  shadows = _REFLECTION_SHADOW_NAMES[f.reflection_shadows]
  return Row(feature="reflections", setting=setting, resolved="traced", why=f"shadows {shadows}")


def _gi(s: RenderSettings, f: Features) -> Row:
  """Probe GI."""
  setting = f"gi.enabled={s.gi.enabled}"
  return Row(feature="gi", setting=setting, resolved="probes" if f.gi else "off")


def _sampling(s: RenderSettings, f: Features) -> Row:
  """Anti-aliasing samples."""
  n = s.aa.spp if f.any_rgb else 1
  return Row(feature="sampling", setting=f"aa.spp={s.aa.spp}", resolved=f"{n}x{n} spp")
