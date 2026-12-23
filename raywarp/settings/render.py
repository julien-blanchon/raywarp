"""The complete configuration of a render, `RenderSettings`: one frozen group per subsystem, with
the runtime "group.field" addressing (`replace`, `flat`, `diff`, `fields_table`).

`RenderSettings()` is every group at its own defaults, which are the values of the preset
`presets.BALANCED`. Why each default was chosen: docs/settings.md.
"""

from __future__ import annotations

import dataclasses
import functools
from collections.abc import Callable, Mapping
from typing import Final, final, get_args

from raywarp._base.named import field_value, replace_named
from raywarp.settings.atmosphere import Atmosphere
from raywarp.settings.effects import GI, Reflections, Transparency
from raywarp.settings.fields import OutputKind, Rebuild
from raywarp.settings.imaging import Exposure, Grading, deferred
from raywarp.settings.lighting import Environment, Lights, Shadows
from raywarp.settings.openpbr import OpenPBR
from raywarp.settings.outputs import (
  ColorOutput,
  DepthOutput,
  Outputs,
  internal_half_motion,
  internal_sqrt_hdr,
)
from raywarp.settings.performance import Performance
from raywarp.settings.sampling import AntiAliasing
from raywarp.settings.sensor import IDENTITY_RESPONSE, Sensor
from raywarp.settings.surfaces import Post, Surfaces

type SettingsGroup = (
  Outputs
  | AntiAliasing
  | Shadows
  | Lights
  | Environment
  | Reflections
  | Transparency
  | GI
  | Surfaces
  | Post
  | Atmosphere
  | Exposure
  | Grading
  | Sensor
  | Performance
  | OpenPBR
)
# The group classes, for `isinstance` (the members of `SettingsGroup`).
# Final[...]: `get_args` is typed as returning `Any`s.
_GROUP_TYPES: Final[tuple[type[SettingsGroup], ...]] = get_args(SettingsGroup.__value__)


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class FieldInfo:
  """One row of `RenderSettings.fields_table()`.

  Attributes:
    name: "group.field".
    runtime: R (True: no kernel depends on it) or C (False: part of `Features`).
    in_memory: a change is one write to GPU memory (`fields.memory_field`).
    rebuild: what a change rebuilds besides the kernels (None: nothing).
    default: the default value.
  """

  name: str
  runtime: bool
  in_memory: bool
  rebuild: Rebuild | None
  default: object


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class RenderSettings:
  """Feature switches of a `Renderer`, one frozen group per subsystem (see the module docstring).
  Every field can be changed with `replace` or, on a live renderer, `Renderer.update_settings`.

  Attributes:
    outputs: what is written (`Outputs`).
    aa: anti-aliasing (`AntiAliasing`).
    shadows: shadow rays (`Shadows`).
    lighting: light shading (`Lights`).
    environment: image-based lighting and background (`Environment`).
    reflections: traced reflections (`Reflections`).
    transparency: translucent layers (`Transparency`).
    gi: probe GI (`GI`).
    openpbr: local OpenPBR lobes and their angular integration (`OpenPBR`).
    surfaces: textures, normals, culling (`Surfaces`).
    post: the tone mapper (`Post`).
    atmosphere: distance fog and haze (`Atmosphere`).
    exposure: automatic or manual exposure (`Exposure`).
    grading: white balance and colour grading (`Grading`).
    sensor: camera and depth sensor effects (chromatic aberration among them), runtime and off by
      default (`Sensor`).
    performance: kernel build, traversal and rebuild choices that never change pixels
      (`Performance`).
  """

  outputs: Outputs = dataclasses.field(default=Outputs(rgb=ColorOutput()))
  aa: AntiAliasing = dataclasses.field(default=AntiAliasing())
  shadows: Shadows = dataclasses.field(default=Shadows())
  lighting: Lights = dataclasses.field(default=Lights())
  environment: Environment = dataclasses.field(default=Environment())
  reflections: Reflections = dataclasses.field(default=Reflections())
  transparency: Transparency = dataclasses.field(default=Transparency())
  gi: GI = dataclasses.field(default=GI())
  openpbr: OpenPBR = dataclasses.field(default=OpenPBR())
  surfaces: Surfaces = dataclasses.field(default=Surfaces())
  post: Post = dataclasses.field(default=Post())
  atmosphere: Atmosphere = dataclasses.field(default=Atmosphere())
  exposure: Exposure = dataclasses.field(default=Exposure())
  grading: Grading = dataclasses.field(default=Grading())
  sensor: Sensor = dataclasses.field(default=Sensor())
  performance: Performance = dataclasses.field(default=Performance())

  def __post_init__(self) -> None:
    """Checks that every group is an instance of its class (TypeError). The checks across groups
    wait for `check` (the `Renderer` runs it), so that a chain of `replace` calls may request an
    effect's output after the effect."""
    for f in dataclasses.fields(self):
      want = type(f.default)
      value = field_value(self, f.name)
      if not isinstance(value, want):
        raise TypeError(f"{f.name} must be a {want.__name__}, got {type(value).__name__}")

  def check(self, declared: frozenset[str] = frozenset()) -> None:
    """Raises ValueError for groups that do not fit together: the sensor's effects and the post
    anti-aliasing without their outputs (`Sensor.check_outputs`), the penumbra filter with more
    samples than it filters, the contact AO on a depth output that is not planar, and values
    that do nothing because the effect they belong to is off (`_NEEDS`). `Renderer` runs it on
    construction and on `update_settings`, with its `declared` per-world fields."""
    self._check_used(declared)
    self.sensor.check_outputs(self.outputs)
    if self.taa_enabled() and self.aa.spp != 1:
      raise ValueError('aa.spp > 1 needs aa.mode="none": temporal anti-aliasing ("taa") takes one sample per pixel')
    self._check_penumbra_filter()
    if self.aa.scale < 1.0 and not self.aa.taa_enabled():
      raise ValueError('aa.scale < 1.0 requires aa.mode="taa" and aa.spp=1')
    if self.sensor.traces_rows() and self.centred_outputs():
      raise ValueError(
        f'sensor.ray_rolling_shutter beside {sorted(self.centred_outputs())} needs aa.mode="none": the pixel-centre '
        "geometry of a TAA frame has one camera pose, not one per row"
      )
    if self.contact_ao() and self.outputs.depth is not None and self.outputs.depth.convention != "planar":
      # The contact AO places points from planar depth (`shade/ao/contact.py`).
      raise ValueError('lighting.contact_ao > 0 needs a planar depth output (outputs.depth.convention="planar"); set it to 0')
    if self.aa.scale < 1.0:
      unsupported = self.outputs.kinds & {"direct", "indirect", "shadow", "motion"}
      if unsupported:
        raise ValueError(f"outputs {sorted(unsupported)} have the traced image's resolution: they need aa.scale=1.0")
      if self.sensor.motion_blur > 0.0:
        raise ValueError("sensor.motion_blur needs the motion at the output's resolution: use aa.scale=1.0")

  def _check_penumbra_filter(self) -> None:
    """Raises ValueError for `shadows.filter="penumbra"` on shadows it does not filter
    (`soft_shadow_filter`). Without shadows, light or a color there is nothing to filter."""
    if self.shadows.filter == "off" or self.soft_shadow_filter():
      return
    if self.shadows.enabled and self.outputs.has_color and self.surfaces.shading != "unlit":
      raise ValueError(
        f'shadows.filter="penumbra" filters 1 or 2 shadow rays of one sample per pixel, got shadows.samples='
        f'{self.shadows.samples} and aa.spp={self.aa.spp}: set shadows.filter="off" to keep them, or shadows.samples '
        "to 1 or 2 and aa.spp to 1 to filter"
      )

  def _check_used(self, declared: frozenset[str]) -> None:
    """Raises ValueError for a value other than the default of a setting that nothing reads."""
    for need in _NEEDS:
      if need.on(self) or need.per_world in declared:
        continue
      for path in need.settings:
        group, _, name = path.partition(".")
        value, default = field_value(self.group(group), name), field_value(_DEFAULTS.group(group), name)
        if value != default:
          raise ValueError(f"{path}={value!r} does nothing without {need.text}: set that, or leave {path} at {default!r}")

  def replace(self, changes: Mapping[str, object] | None = None, /, **groups: object) -> RenderSettings:
    """A copy with changes, each group validated (across groups: `check`): dotted fields in a
    mapping (`replace({"shadows.samples": 4})`) and / or groups by keyword, each a whole group
    (`shadows=Shadows(samples=4)`) or a mapping of its fields (`shadows={"samples": 4}`, over
    the current group); dotted keywords (`**{"shadows.samples": 4}`) work too. Dotted fields
    apply over a group given whole.

    Raises:
      ValueError: for an unknown group or field, or an invalid value.
      TypeError: for a group that is not an instance of its class.
    """
    merged = {**(changes or {}), **groups}
    expanded: dict[str, object] = {}
    for key, value in merged.items():
      if key in _GROUPS and isinstance(value, Mapping):
        for name, v in value.items():
          dotted_key = f"{key}.{name}"
          if dotted_key not in merged:
            expanded[dotted_key] = v
      else:
        expanded[key] = value
    changes = expanded
    whole: dict[str, object] = {}
    fields: dict[str, dict[str, object]] = {}
    for key, value in changes.items():
      group, dotted, name = key.partition(".")
      if group not in _GROUPS:
        raise ValueError(f"unknown setting {key!r}: groups are {sorted(_GROUPS)} (or 'group.field')")
      if dotted:
        if name not in _GROUPS[group]:
          raise ValueError(f"unknown setting {key!r}: {group} has {sorted(_GROUPS[group])}")
        fields.setdefault(group, {})[name] = value
      else:
        whole[group] = value
    for group, values in fields.items():
      base = whole.get(group, self.group(group))
      if not isinstance(base, _GROUP_TYPES):
        raise TypeError(f"{group} must be a settings group, got {type(base).__name__}")
      whole[group] = replace_named(base, values)
    return replace_named(self, whole)

  def centred_outputs(self) -> frozenset[OutputKind]:
    """The outputs a TAA frame traces again at the pixel centres: those that describe the first
    surface. The motion of a traced rolling shutter stays the image's (one pose per row)."""
    if not self.taa_enabled():
      return frozenset()
    return self.outputs.geometry - (frozenset({"motion"}) if self.sensor.traces_rows() else frozenset())

  def written_outputs(self) -> Outputs:
    """The outputs the render writes: `outputs` plus internal buffers required by deferred display,
    TAA or contact AO."""
    if not self.deferred_display():
      return self.outputs
    kinds = self.outputs.kinds
    added: dict[str, object] = {}
    taa = self.taa_enabled()
    if taa and self.outputs.motion is None:
      added["motion"] = internal_half_motion()
    if "hdr" not in kinds:
      added["hdr"] = internal_sqrt_hdr()
    if (self.contact_ao() or taa) and "depth" not in kinds:
      added["depth"] = DepthOutput()
    return replace_named(self.outputs, added) if added else self.outputs

  def taa_enabled(self) -> bool:
    """Whether the 1-spp TAA pass runs (`aa.mode == 'taa'` on color renders)."""
    return self.aa.taa_enabled() and self.outputs.has_color

  def upscales(self) -> bool:
    """Whether TAA builds the outputs from a smaller traced image (`aa.scale < 1`)."""
    return self.aa.scale < 1.0 and self.taa_enabled()

  def soft_shadow_filter(self) -> bool:
    """Whether 1- or 2-ray blue-noise blocker-distance penumbra filtering runs (`penumbra` mode)."""
    return (
      self.shadows.filter == "penumbra"
      and self.shadows.enabled
      and self.shadows.samples in (1, 2)
      and self.aa.spp == 1
      and self.outputs.has_color
      and self.surfaces.shading != "unlit"
    )

  def deferred_without_auto(self) -> bool:
    """Whether deferred display is required for a reason other than automatic exposure."""
    return self.outputs.has_color and deferred(
      auto_exposure=False,
      aberration=self.sensor.aberration,
      grading=self.grading,
      contact_ao=self.contact_ao(),
      bloom=self.post.bloom_strength,
      taa=self.taa_enabled(),
      soft_filter=self.soft_shadow_filter(),
    )

  def deferred_display(self) -> bool:
    """Whether the display is written by the deferred display pass from the frame's HDR image
    (`core/post/display/deferred.py`): automatic exposure, chromatic aberration, grading, contact
    AO, bloom or TAA with a color output."""
    return self.auto_exposure() or self.deferred_without_auto()

  def contact_ao(self) -> float:
    """The contact AO's strength (`lighting.contact_ao`; 0 unlit or without a color output)."""
    return self.lighting.contact_ao if self.outputs.has_color and self.surfaces.shading != "unlit" else 0.0

  def depth_with_rgb(self) -> bool:
    """Whether every camera writing the color writes its depth too (`CameraSpec.outputs` leaving
    it out): the input of contact AO and TAA."""
    return self.contact_ao() > 0.0 or self.taa_enabled()

  def auto_exposure(self) -> bool:
    """Whether every camera image is metered (`exposure.mode` "auto"): a color output of lit
    shading ("unlit" shows the base colors as they are)."""
    return self.exposure.mode == "auto" and self.outputs.has_color and self.surfaces.shading != "unlit"

  def group(self, name: str) -> SettingsGroup:
    """The settings group `name` (a name known only at runtime: "shadows", ...)."""
    value = field_value(self, name)
    if not isinstance(value, _GROUP_TYPES):  # `__post_init__` checked every group's type
      raise TypeError(f"{name} is not a settings group")
    return value

  def flat(self) -> dict[str, object]:
    """The "group.field" -> value table of every field."""
    return {
      f"{group}.{f.name}": field_value(self.group(group), f.name)
      for group in _GROUPS
      for f in dataclasses.fields(self.group(group))
    }

  def diff(self, other: RenderSettings) -> dict[str, object]:
    """The "group.field" values of `other` that differ from this one's (`self.replace(**d) ==
    other`)."""
    mine = self.flat()
    return {k: v for k, v in other.flat().items() if mine[k] != v}

  def differs_in_memory_only(self, other: RenderSettings) -> bool:
    """Whether the frames of `other` run the same launches over the same arrays as this one's: every
    field that differs is read from GPU memory (`fields.memory_field`) and turns nothing on or
    off."""
    return self.diff(other).keys() <= _memory_fields() and self._switched_on() == other._switched_on()

  def _switched_on(self) -> tuple[object, ...]:
    """What the values of memory fields turn on (they are numbers: 0 or an identity is off)."""
    return (
      self.written_outputs(),
      self.deferred_without_auto(),
      self.atmosphere.fog,
      self.grading.on,
      self.grading.lut is not None,
      self.sensor.aberration > 0.0,
      any(self.sensor.vignette),
      self.sensor.response != IDENTITY_RESPONSE,
      self.post.dof_aperture > 0.0,
    )

  @classmethod
  def fields_table(cls) -> list[FieldInfo]:
    """Every field, walked from the groups' metadata: name, runtime, rebuild, default (the value
    in `RenderSettings()`: e.g. `outputs.rgb` is a `ColorOutput()` there, None in `Outputs()`)."""
    defaults = cls()
    return [
      FieldInfo(
        name=f"{group}.{f.name}",
        runtime=bool(f.metadata.get("runtime")),
        in_memory=bool(f.metadata.get("in_memory")),
        rebuild=f.metadata.get("rebuild"),
        default=field_value(defaults.group(group), f.name),
      )
      for group in _GROUPS
      for f in dataclasses.fields(defaults.group(group))
    ]

  def rebuild_inputs(self, rebuild: Rebuild) -> tuple[object, ...]:
    """The values of the fields whose change rebuilds `rebuild` (part of that structure's key:
    `core/pipeline/baked.py`)."""
    return tuple(field_value(self.group(group), name) for group, name in _rebuild_fields(rebuild))


@functools.cache
def _memory_fields() -> frozenset[str]:
  """The names of the fields the kernels read from GPU memory."""
  return frozenset(f.name for f in RenderSettings.fields_table() if f.in_memory)


@functools.cache
def _rebuild_fields(rebuild: Rebuild) -> tuple[tuple[str, str], ...]:
  """The (group, field) names whose metadata names `rebuild`."""
  rows = RenderSettings.fields_table()
  return tuple((g, n) for g, _, n in (f.name.partition(".") for f in rows if f.rebuild == rebuild))


# Group name -> its field names.
_DEFAULTS: Final = RenderSettings()
_GROUPS: Final = {
  g.name: frozenset(f.name for f in dataclasses.fields(_DEFAULTS.group(g.name))) for g in dataclasses.fields(RenderSettings)
}


@final
@dataclasses.dataclass(frozen=True, kw_only=True)
class _Need:
  """Settings that only an effect reads.

  Attributes:
    settings: their "group.field" names.
    on: whether the settings turn the effect on.
    text: how to turn it on.
    per_world: the per-world field that turns it on too ("": none).
  """

  settings: tuple[str, ...]
  on: Callable[[RenderSettings], bool]
  text: str
  per_world: str = ""


# The settings `RenderSettings.check` refuses while their effect is off. Not those of an effect with
# a switch of its own (`shadows.enabled`, `gi.enabled`, `surfaces.shading`, ...) or that the scene
# turns on, nor the color of a fog or fill whose strength is 0: `Renderer.explain` lists them as
# unused.
_NEEDS: Final = (
  _Need(settings=("exposure.ev100",), on=lambda s: s.exposure.mode == "manual", text='exposure.mode="manual"'),
  _Need(
    settings=tuple(f"exposure.{name}" for name in ("metering", "key", "compensation", "min_ev", "max_ev", "adaptation")),
    on=lambda s: s.exposure.mode == "auto",
    text='exposure.mode="auto"',
  ),
  _Need(
    settings=("exposure.frame_time",),
    on=lambda s: s.exposure.mode == "auto" and s.exposure.adaptation == "continuous",
    text='exposure.mode="auto" and exposure.adaptation="continuous"',
  ),
  _Need(settings=("post.dof_focus_distance",), on=lambda s: s.post.dof_aperture > 0.0, text="post.dof_aperture > 0"),
  _Need(
    settings=("post.bloom_threshold", "post.bloom_knee"),
    on=lambda s: s.post.bloom_strength > 0.0,
    text="post.bloom_strength > 0",
  ),
  _Need(
    settings=("sensor.full_well", "sensor.read_noise"),
    on=lambda s: s.sensor.noise,
    text="sensor.noise=True",
    per_world="sensor.noise",
  ),
  _Need(
    settings=("sensor.ray_rolling_shutter",),
    on=lambda s: s.sensor.rolling_shutter > 0.0,
    text="sensor.rolling_shutter > 0",
  ),
  _Need(
    settings=("sensor.baseline", "sensor.disparity_noise", "sensor.disparity_step"),
    on=lambda s: s.sensor.depth == "stereo",
    text='sensor.depth="stereo"',
  ),
  _Need(settings=("sensor.range_noise",), on=lambda s: s.sensor.depth == "range", text='sensor.depth="range"'),
  _Need(
    settings=tuple(f"sensor.{name}" for name in ("min_depth", "max_depth", "dropout", "edge_dropout", "edge_threshold")),
    on=lambda s: s.sensor.depth != "off",
    text='sensor.depth="stereo" or "range"',
  ),
  _Need(
    settings=("sensor.edge_threshold",),
    on=lambda s: s.sensor.edge_dropout > 0.0,
    text="sensor.edge_dropout > 0",
  ),
  _Need(
    settings=("atmosphere.start", "atmosphere.end"),
    on=lambda s: s.atmosphere.end > s.atmosphere.start,
    text="atmosphere.end > atmosphere.start",
    per_world="fog.range",
  ),
  _Need(
    settings=("atmosphere.height_falloff", "atmosphere.base_height"),
    on=lambda s: s.atmosphere.haze > 0.0,
    text="atmosphere.haze > 0",
    per_world="fog.range",
  ),
)


def mapped(
  base: RenderSettings, fields: Mapping[str, object | None], overrides: Mapping[str, object] | None = None
) -> RenderSettings:
  """How a foreign render config becomes `RenderSettings`, one rule for every adapter (MuJoCo
  Warp's `create_render_context`, Newton's `RenderConfig`, Isaac Lab's `RaywarpRendererCfg`,
  mjlab's sensor flags): `base` (the default, `RenderSettings()`, unless the caller gives its
  own), then the config's mapped `fields` ("group.field" keys; None: the config leaves it unset,
  `base`'s kept), then the user's dotted `overrides` (their keys win)."""
  given = {key: value for key, value in fields.items() if value is not None}
  return base.replace(**given).replace(**dict(overrides or {}))
