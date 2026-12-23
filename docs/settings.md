# Settings and presets

`rw.RenderSettings` holds every option of the renderer, in groups such as `shadows` or `gi`. Every way
into raywarp (MuJoCo, Newton, Isaac Lab, USD, the viewer) uses the same settings and defaults.

```python
import raywarp as rw

s = rw.RenderSettings()  # the defaults
s = s.replace(rw.FAST)  # a preset over them
s = s.replace({"shadows.samples": 2, "outputs": rw.Outputs.of("rgb", "depth")})  # then any field
print(rw.RenderSettings().diff(s))  # what differs from the defaults
```

Settings are immutable: `replace` returns a new object. A wrong name or value raises an error that names
the field. So does a value that has no effect in the chosen mode, such as `exposure.ev100` while exposure is
automatic.

On a live renderer, use `r.update_settings(...)` with the same arguments.

## Presets

A preset is a plain dict from `"group.field"` to a value. There are three. `BALANCED` is the default:
`rw.RenderSettings()` and `rw.RenderSettings().replace(rw.BALANCED)` are equal.

| | `rw.FAST` | `rw.BALANCED` | `rw.QUALITY` |
| --- | --- | --- | --- |
| meant for | training on many small images | most uses | still images and video |
| `aa.mode` | `"none"` | `"taa"` | `"taa"` |
| `reflections.enabled` | `False` | `True` | `True` |
| `reflections.max_exact` | `None` | 2 | 2 |
| `lighting.area_lights` | `"point"` | `"ltc"` | `"ltc"` |
| `lighting.max_exact` | 4 | 8 | 8 |
| `lighting.visible_lights` | `False` | `True` | `True` |
| `lighting.contact_ao` | 0 | 0.35 | 0.5 |
| `shadows.max_casters` | 2 | 8 | 8 |
| `shadows.samples` | 1 | 1 | 2 |
| `shadows.filter` | `"off"` | `"off"` | `"penumbra"` |
| `shadows.translucent` | `"off"` | `"transmittance"` | `"transmittance"` |
| `transparency.max_layers` | 3 | 4 | 4 |
| `surfaces.anisotropy` | 1 | 4 | 4 |
| `post.tone_mapper` | `"pbr_neutral"` | `"pbr_neutral"` | `"agx"` |
| `post.bloom_strength` | 0 | 0 | 0.03 |

Your own preset is a dict too:

```python
mine = {**rw.QUALITY, "post.tone_mapper": "pbr_neutral", "post.bloom_strength": 0.0}
s = rw.RenderSettings().replace(mine)
assert rw.RenderSettings().replace(rw.BALANCED) == rw.RenderSettings()
```

<p align="center"><img src="images/presets.webp" alt="The same workshop with FAST, BALANCED and QUALITY" width="100%"></p>

From left to right: `FAST`, `BALANCED`, `QUALITY`. `QUALITY` has soft shadows and another tone mapper.

Which one to choose:

- **Only depth or labels:** any preset. If no colour is requested, nothing is shaded.
- **Colour for training:** `FAST`, then add back what the policy has to see, for example
  `reflections.enabled=True` for mirrors.
- **Evaluation, video, datasets:** `BALANCED`, or `QUALITY` when time matters less.

## What each group does

**`aa`, smooth edges.** `mode="taa"` traces one ray per pixel, at a slightly different place each
frame, and averages over time. It needs a few frames to settle after a reset. `mode="none"` makes
every frame independent; add `spp=2` for 2 x 2 rays per pixel.

`aa.scale` below 1 traces a smaller image and builds the full-size one from several frames. 0.67, the
lowest value, traces less than half of the pixels.

Use it for many worlds or a high resolution; one small image gains little. At 1920 x 1080 it takes 23 to 49 % off the
frame time, depending on the scene ([measurements](performance.md#benchmarks)).
The picture is worse than a full trace in three ways: things in motion are softer, a moving shadow leaves
more faint outlines for some frames, and slats and wires thinner than a pixel sparkle more.

It needs `mode="taa"`. `rgb`, `hdr` and `luminance` are upscaled; depth, labels, normals and the other
surface outputs keep the full resolution and the pixel centres. `motion`, `direct`, `indirect`, `shadow`,
motion blur and decals need `aa.scale=1` and raise otherwise.

Two renders with the same `seed` give the same 8-bit image. Their `hdr` is equal up to float rounding (about 1e-7 of a pixel's
value), because the GPU adds a pixel's reflections in any order. A world that was just reset renders like a new one.

**`shadows`.** Each point traces shadow rays to its `max_casters` strongest lights (1 to 8, or `None` for all); the shadows of the
others are estimated from those. `samples` above 1 gives large lights soft shadows. `filter="penumbra"` smooths them:
it works on 1 or 2 samples with `aa.spp=1`, and raises with more.
`QUALITY` uses the filter, so for more samples set both: `{**rw.QUALITY, "shadows.samples": 8, "shadows.filter": "off"}`.
`translucent` decides what glass does to a shadow: nothing (`"off"`), or tinted light through it.

**`lighting`.** `area_lights="ltc"` shades lights with their real size, `"point"` as points.
`max_exact` is the number of lights shaded in full per point, 1 to 8 or `None` for all; the rest are added in a
simpler form. Shadows are only traced for the lights shaded in full, so `max_casters` above `max_exact` adds nothing.
With 4 lights or fewer neither limit applies: every light is shaded in full and traced.
From 17 lights on, a grid stores which lights each part of the scene can see.
`fill` adds constant light everywhere, and `contact_ao` darkens the ground under moving objects.

**`gi`, indirect light.** raywarp bakes a grid of light probes from the fixed scenery on the first
render and reads it afterwards, so it adds no rays per frame. Moving objects receive this light but
do not change it. Turn it off (`gi.enabled=False`) for open outdoor scenes. Under randomisation, see
[indirect light per world](domain_randomisation.md#indirect-light).

**`reflections`.** One reflected ray on surfaces smoother than `max_roughness`.

**`transparency`.** Glass and other see-through surfaces. Up to `max_layers` surfaces along a ray are
lit; the ones beyond only tint it.

**`environment`.** The sky: whether it lights the scene (`enabled`), and whether it shows as the
background (`background`, else `background_color`).

**`exposure`.** `mode="auto"` measures each camera image. By default it does so on the first frame
and then keeps the value until `reset_worlds`; `adaptation="continuous"` follows the scene.
`mode="manual"` uses `ev100`. Units: [scenes](scenes.md#units-and-exposure).

**`post`.** `tone_mapper` turns linear light into display colours: `"pbr_neutral"` keeps object colours
as authored, `"agx"` is softer in the highlights, `"aces"`, `"aces_rtx"` and `"clamp"` are the
others. `bloom_strength` adds glow. `dof_aperture` above 0 gives depth of field, focused at
`dof_focus_distance`.

**`grading`.** White balance (`kelvin`, `tint`), `lift`, `gamma`, `gain`, `saturation`, and a colour
table: `lut` takes a `.cube` file or a built-in name such as `"warm"` or `"filmic"`.
`Renderer.set_lut` changes the table on a live renderer and accepts one table per world.

**`atmosphere`.** Distance fog between `start` and `end`, exponential `haze`, and fog that thins with
height (`height_falloff`).

**`sensor`.** Camera and depth-sensor faults: [cameras](cameras.md#camera-and-depth-noise).

**`surfaces`.** `shading="unlit"` shows plain colours with no light at all. `anisotropy` keeps textures
sharp at grazing angles.

**`performance`.** `traversal` picks the tracer ([install](install.md#which-gpu-runs-what)). The other two
change the speed only.

**`outputs`.** Which images to write: [cameras](cameras.md#outputs).

Some combinations are refused, with a message that says what to change. The common ones are `aa.spp`
above 1 with TAA, radial depth with `lighting.contact_ao`, and a value whose effect is at zero, such as
`post.bloom_threshold` without `post.bloom_strength`.

An effect with an on/off switch keeps its other settings while it is off: `shadows.samples` stays when
`shadows.enabled=False`. `print(r.explain())` lists such values as unused.

## Changing settings while running

```python
b = rw.SceneBuilder()
b.add_instance("sphere", size=(0.5, 0.0, 0.0))
r = rw.Renderer(rw.upload(b.build(), "cpu"), nworld=1, cameras=[rw.CameraSpec()], resolution=(32, 24))
r.update_settings({"exposure.compensation": 0.5, "reflections.enabled": False})
```

A change takes effect on the next frame. Whether it can compile something is described in
[the one-time setup](install.md#the-one-time-setup). Two kinds of change have a cost of their own:

- a `gi` field, or `transparency.max_layers`, bakes the indirect light again;
- a graph from `r.capture` has to be captured again, unless every changed field is marked
  "in place" in the [table below](#all-fields). `post.dof_aperture`, `atmosphere.start` and `atmosphere.end` are in
  place too, except when the change turns the effect on: then the graph raises and asks you to capture again.

## Recipes

Three more looks, as overrides of the defaults:

```python
# Plain colours, no lighting.
unlit = {"aa.mode": "none", "surfaces.shading": "unlit", "surfaces.anisotropy": 1}

# Slow and careful, to compare the faster settings against. Not a path-traced ground truth.
reference = {
  "aa.mode": "none",
  "aa.spp": 2,
  "shadows.samples": 8,
  "shadows.max_casters": None,
  "lighting.max_exact": None,
  "reflections.max_exact": None,
  "reflections.shadows": "sun",
  "transparency.max_layers": 8,
}

# The base for USD stages that were authored with Omniverse render settings.
rtx_look = {
  "gi.normal_bias": 0.3,
  "lighting.max_exact": None,
  "lighting.light_grid_cell": 0.5,
  "reflections.max_exact": None,
  "reflections.shadows": "sun",
  "shadows.max_casters": 8,
  "shadows.translucent": "clear",
  "post.tone_mapper": "aces_rtx",
}
for look in (unlit, reference, rtx_look):
  rw.RenderSettings().replace(look).check()
```

`rw.formats.usd.settings(stage)` reads the render settings stored in a USD stage (`rtx:*` and
`omni:rtx:*`) and returns `RenderSettings`. Loading a stage never applies them on its own.

## All fields

Generated from the code. "In place" fields can change under a captured graph; after any other change,
capture it again.

<details><summary>Every setting and its default</summary>

<!-- settings-table:begin (generated by tools/settings_table.py from RenderSettings.fields_table(); do not edit) -->
| setting | default | a change |
| --- | --- | --- |
| `outputs.rgb` | `ColorOutput(channels=4, dtype='uint8', planar=False, alpha=False)` |  |
| `outputs.depth` | `None` |  |
| `outputs.seg` | `None` |  |
| `outputs.semantic` | `None` |  |
| `outputs.hdr` | `None` |  |
| `outputs.albedo` | `None` |  |
| `outputs.normal` | `None` |  |
| `outputs.position` | `None` |  |
| `outputs.uv` | `None` |  |
| `outputs.material` | `None` |  |
| `outputs.roughness` | `None` |  |
| `outputs.metallic` | `None` |  |
| `outputs.emission` | `None` |  |
| `outputs.direct` | `None` |  |
| `outputs.indirect` | `None` |  |
| `outputs.shadow` | `None` |  |
| `outputs.luminance` | `None` |  |
| `outputs.motion` | `None` |  |
| `aa.spp` | `1` |  |
| `aa.mode` | `'taa'` |  |
| `aa.scale` | `1.0` |  |
| `shadows.enabled` | `True` |  |
| `shadows.samples` | `1` |  |
| `shadows.max_casters` | `8` |  |
| `shadows.translucent` | `'transmittance'` |  |
| `shadows.filter` | `'off'` |  |
| `lighting.area_lights` | `'ltc'` |  |
| `lighting.light_grid` | `'auto'` |  |
| `lighting.light_grid_cell` | `1.0` | builds the light grid again |
| `lighting.camera_light` | `'auto'` |  |
| `lighting.fill` | `0.0` |  |
| `lighting.fill_color` | `(1.0, 1.0, 1.0)` |  |
| `lighting.emissive_lights` | `True` |  |
| `lighting.max_exact` | `8` |  |
| `lighting.visible_lights` | `True` |  |
| `lighting.contact_ao` | `0.35` |  |
| `lighting.multi_bounce_ao` | `True` |  |
| `lighting.directional_specular_ao` | `True` |  |
| `environment.enabled` | `'auto'` |  |
| `environment.background` | `True` |  |
| `environment.background_color` | `(0.0, 0.0, 0.0)` |  |
| `reflections.enabled` | `True` |  |
| `reflections.max_roughness` | `0.5` |  |
| `reflections.shadows` | `'sun'` |  |
| `reflections.max_exact` | `2` |  |
| `transparency.enabled` | `'auto'` |  |
| `transparency.max_layers` | `4` | bakes the indirect light again |
| `gi.enabled` | `True` | bakes the indirect light again |
| `gi.spacing` | `None` | bakes the indirect light again |
| `gi.max_probes` | `32768` | bakes the indirect light again |
| `gi.bounds` | `None` | bakes the indirect light again |
| `gi.rays` | `1024` | bakes the indirect light again |
| `gi.normal_bias` | `0.1` | bakes the indirect light again |
| `gi.update_every` | `0` |  |
| `gi.bake_updates` | `8` | bakes the indirect light again |
| `gi.relight` | `'on_change'` |  |
| `openpbr.diffuse_roughness` | `'auto'` |  |
| `openpbr.layers` | `'auto'` |  |
| `surfaces.textures` | `'auto'` |  |
| `surfaces.backface_culling` | `True` |  |
| `surfaces.anisotropy` | `4` |  |
| `surfaces.shading` | `'pbr'` |  |
| `surfaces.foliage_mip_coverage` | `0.0` |  |
| `post.tone_mapper` | `'pbr_neutral'` |  |
| `post.bloom_strength` | `0.0` |  |
| `post.bloom_threshold` | `1.6` |  |
| `post.bloom_knee` | `0.2` |  |
| `post.dof_aperture` | `0.0` | in place |
| `post.dof_focus_distance` | `2.0` | in place |
| `atmosphere.color` | `(0.5, 0.5, 0.5)` | in place |
| `atmosphere.start` | `0.0` | in place |
| `atmosphere.end` | `0.0` | in place |
| `atmosphere.haze` | `0.0` | in place |
| `atmosphere.height_falloff` | `0.0` |  |
| `atmosphere.base_height` | `0.0` |  |
| `exposure.mode` | `'auto'` |  |
| `exposure.ev100` | `14.96578428466209` | in place |
| `exposure.metering` | `'average'` |  |
| `exposure.key` | `0.18` |  |
| `exposure.compensation` | `0.0` |  |
| `exposure.min_ev` | `-6.0` |  |
| `exposure.max_ev` | `20.0` |  |
| `exposure.adaptation` | `'locked'` |  |
| `exposure.frame_time` | `0.03333333333333333` |  |
| `grading.kelvin` | `6504.0` | in place |
| `grading.tint` | `0.0` | in place |
| `grading.lift` | `(0.0, 0.0, 0.0)` | in place |
| `grading.gamma` | `(1.0, 1.0, 1.0)` | in place |
| `grading.gain` | `(1.0, 1.0, 1.0)` | in place |
| `grading.saturation` | `1.0` | in place |
| `grading.lut` | `None` | in place |
| `grading.lut_strength` | `1.0` | in place |
| `grading.lut_input_space` | `'display'` |  |
| `sensor.rolling_shutter` | `0.0` |  |
| `sensor.motion_blur` | `0.0` |  |
| `sensor.vignette` | `(0.0, 0.0, 0.0)` | in place |
| `sensor.noise` | `False` |  |
| `sensor.full_well` | `4000.0` | in place |
| `sensor.read_noise` | `3.0` | in place |
| `sensor.bits` | `0` |  |
| `sensor.response` | `(1.0, 1.0, 0.5, 1.0)` | in place |
| `sensor.aberration` | `0.0` | in place |
| `sensor.depth` | `'off'` |  |
| `sensor.baseline` | `0.05` |  |
| `sensor.disparity_noise` | `0.08` |  |
| `sensor.disparity_step` | `0.03125` |  |
| `sensor.range_noise` | `(0.0012, 0.4, 0.0019)` |  |
| `sensor.min_depth` | `0.1` |  |
| `sensor.max_depth` | `10.0` |  |
| `sensor.dropout` | `0.0` |  |
| `sensor.edge_dropout` | `0.0` |  |
| `sensor.edge_threshold` | `0.05` |  |
| `sensor.ray_rolling_shutter` | `False` |  |
| `sensor.prnu_sigma` | `0.0` |  |
| `sensor.dsnu_sigma` | `0.0` |  |
| `sensor.bayer` | `'off'` |  |
| `sensor.jpeg_quality` | `0` |  |
| `performance.traversal` | `'auto'` |  |
| `performance.render_order` | `'auto'` |  |
| `performance.rebuild_every` | `64` |  |
<!-- settings-table:end -->

</details>
