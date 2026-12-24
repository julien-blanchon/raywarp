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
| `lighting.contact_ao` | 0 | 0.5 | 0.5 |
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
every frame independent; add `spp=2` for 2 x 2 rays per pixel. TAA also moves the rays of the `direct`, `indirect` and
`shadow` [outputs](cameras.md).

`aa.scale` below 1 traces a smaller image and builds the full-size one from several frames. 0.67 traces less
than half of the pixels; a value below 0.66 raises.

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
others are estimated from those. `samples` above 1 gives large lights soft shadows.

`filter="penumbra"` smooths soft shadows. It works on 1 or 2 samples with `aa.spp=1`, and raises with more.
`QUALITY` uses it, so for more samples set both: `{**rw.QUALITY, "shadows.samples": 8, "shadows.filter": "off"}`.
Lights too dim to see are not smoothed, so `hdr` keeps a little of their noise.

`translucent` decides what glass does to a shadow ray: it blocks it (`"off"`), tints the light
(`"transmittance"`) or lets it pass (`"clear"`).

**`lighting`.** `area_lights="ltc"` shades lights with their real size, `"point"` as points.

| lights in the scene | what happens at each point |
| --- | --- |
| up to 4 | every light is shaded in full, with its shadow |
| 5 and more | the `max_exact` strongest are shaded in full (1 to 8, or `None` for all), the rest in a simpler form |
| 17 and more | the same, and a stored grid says which lights the point can see |

Only lights shaded in full get shadow rays, so `max_casters` above `max_exact` adds nothing.

`fill` adds constant light everywhere. `contact_ao` darkens the indirect light close to moving objects: 1 takes away
all the light they block. The default is 0.5, because lit objects also send light back, which raywarp does not add
([what it costs](#what-contact-shadows-cost)).

**`gi`, indirect light.** raywarp bakes a grid of light probes from the fixed scenery on the first
render and reads it afterwards, so it adds no rays per frame. Moving objects receive this light but
do not change it. `gi.update_every=N` refines the stored light every N renders; neither setting it
back to 0 nor `reset_worlds` undoes that. Turn indirect light off (`gi.enabled=False`) for open
outdoor scenes. Under randomisation, see
[indirect light per world](domain_randomisation.md#indirect-light).

**`reflections`.** One reflected ray on surfaces smoother than `max_roughness`.

**`transparency`.** Glass and other see-through surfaces. Up to `max_layers` surfaces along a ray are
lit; the ones beyond only tint it. With `enabled=False`, clear glass is not there at all
([what else changes](performance.md#turn-off-what-you-do-not-need)).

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

**`performance`.** `traversal` picks the tracer ([install](install.md#which-gpu-runs-what)). `rebuild_every`
changes the speed only.

**`outputs`.** Which images to write: [cameras](cameras.md#outputs).

Some combinations are refused, with a message that says what to change. The common ones are `aa.spp`
above 1 with TAA, and a value whose effect is at zero, such as `post.bloom_threshold` without `post.bloom_strength`.

An effect with an on/off switch keeps its other settings while it is off: `shadows.samples` stays when
`shadows.enabled=False`. `print(r.explain())` lists such values as unused.

### What contact shadows cost

They are on by default (off in `rw.FAST`); `lighting.contact_ao=0` turns them off, and then they cost nothing.
Measured with the default settings on an RTX PRO 6000:

| scene | worlds | image | adds | share of the frame |
| --- | --- | --- | --- | --- |
| robot arm | 1 | 512x512 | 0.05 ms | 8.4 % |
| robot arm | 64 | 128x128 | 0.06 ms | 6.2 % |
| robot arm | 64 | 512x512 | 0.16 ms | 2.5 % |
| robot arm, lens model | 64 | 512x512 | 0.28 ms | 4.1 % |
| robot arm | 64 | 1920x1080 | 0.69 ms | 1.8 % |
| robot arm | 4,096 | 128x128 | 0.68 ms | 2.1 % |
| 200 loose objects | 64 | 512x512 | 0.50 ms | 8.5 % |
| robot arm in a detailed workshop | 64 | 512x512 | 0.12 ms | 0.2 % |

The cost is about 0.05 ms per frame, plus the pixels near moving objects times the objects that overlap there.
Without moving objects it is zero.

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

<details><summary>Every setting: meaning, allowed values, default</summary>

<!-- settings-table:begin (generated by tools/settings_table.py from RenderSettings.fields_table(); do not edit) -->
| setting | meaning | values | default | a change |
| --- | --- | --- | --- | --- |
| `outputs.rgb` | the display color | `ColorOutput` or `None` | `ColorOutput(channels=4, dtype='uint8', planar=False, alpha=False)` |  |
| `outputs.depth` | depth of the first hit | `DepthOutput` or `None` | `None` |  |
| `outputs.seg` | instance segment id of the first hit, -1 on a miss | `IdOutput` or `None` | `None` |  |
| `outputs.semantic` | semantic class id of the first hit, 0 on a miss, 1 unlabeled | `IdOutput` or `None` | `None` |  |
| `outputs.hdr` | linear radiance before exposure and tone mapping, averaged like rgb | `FloatOutput` or `None` | `None` |  |
| `outputs.albedo` | base color of the first hit | `FloatOutput` or `None` | `None` |  |
| `outputs.normal` | normal of the first hit | `NormalOutput` or `None` | `None` |  |
| `outputs.position` | world-space point of the first hit [m] | `FloatOutput` or `None` | `None` |  |
| `outputs.uv` | texture coordinate of the first hit | `FloatOutput` or `None` | `None` |  |
| `outputs.material` | material id of the first hit, -1 without one | `IdOutput` or `None` | `None` |  |
| `outputs.roughness` | roughness of the first hit, with textures | `FloatOutput` or `None` | `None` |  |
| `outputs.metallic` | metallic value of the first hit, with textures | `FloatOutput` or `None` | `None` |  |
| `outputs.emission` | the emission term of the first hit's radiance | `FloatOutput` or `None` | `None` |  |
| `outputs.direct` | the first hit's radiance from the lights | `FloatOutput` or `None` | `None` |  |
| `outputs.indirect` | the first hit's radiance from everything else but its own glow | `FloatOutput` or `None` | `None` |  |
| `outputs.shadow` | visibility of one light at the first hit | `ShadowOutput` or `None` | `None` |  |
| `outputs.luminance` | luminance of the display color | `LuminanceOutput` or `None` | `None` |  |
| `outputs.motion` | screen-space motion of the first hit | `MotionOutput` or `None` | `None` |  |
| `aa.spp` | samples per pixel along each axis: 2 traces 4 rays per pixel | at least 1 | `1` |  |
| `aa.mode` | `'taa'` blends each frame with the ones before; `'none'` renders each frame on its own | `'none'`, `'taa'` | `'taa'` |  |
| `aa.scale` | size of the traced image over the output's, from 2/3 to 1 | in [0.66, 1.0] | `1.0` |  |
| `shadows.enabled` | trace shadow rays for shadow-casting lights | `True`, `False` | `True` |  |
| `shadows.samples` | shadow rays per light | in [1, 256] | `1` |  |
| `shadows.max_casters` | lights that get shadow rays at a point, the strongest first | in [1, 8] or `None` (every light) | `8` |  |
| `shadows.translucent` | whether glass blocks shadow rays, tints the light, or lets it pass | `'off'`, `'transmittance'`, `'clear'` | `'transmittance'` |  |
| `shadows.filter` | `'penumbra'` smooths soft shadows in the image | `'off'`, `'penumbra'` | `'off'` |  |
| `lighting.area_lights` | lights with their real size (`'ltc'`), or as points | `'point'`, `'ltc'` | `'ltc'` |  |
| `lighting.light_grid` | shade only the lights that a stored grid says are visible; `'auto'`: from 17 lights on | `True`, `False` or `'auto'` | `'auto'` |  |
| `lighting.light_grid_cell` | cell size of the light visibility grid [m], a minimum | positive and finite | `1.0` | builds the light grid again |
| `lighting.camera_light` | camera-attached directional light, unshadowed | `True`, `False` or `'auto'` | `'auto'` |  |
| `lighting.fill` | a constant fill added to every lit surface, display-relative | in [0, 0.1] | `0.0` |  |
| `lighting.fill_color` | linear RGB tint of `fill` | 3 numbers | `(1.0, 1.0, 1.0)` |  |
| `lighting.emissive_lights` | glowing panels, tubes and balls also light the scene | `True`, `False` | `True` |  |
| `lighting.max_exact` | lights shaded in full at a point, the strongest first | in [1, 8] or `None` (every light) | `8` |  |
| `lighting.visible_lights` | camera rays see the emitting surface of the area lights flagged `Light.visible_in_primary_ray` | `True`, `False` | `True` |  |
| `lighting.contact_ao` | strength of the contact ambient occlusion of the dynamic objects | in [0, 1] | `0.5` |  |
| `lighting.multi_bounce_ao` | brighten dark corners by the light that bounces more than once in them | `True`, `False` | `True` |  |
| `lighting.directional_specular_ao` | darken reflections of the sky by the direction it is blocked from | `True`, `False` | `True` |  |
| `environment.enabled` | image-based lighting from the scene's environment maps | `True`, `False` or `'auto'` | `'auto'` |  |
| `environment.background` | rays that hit nothing show the environment map | `True`, `False` | `True` |  |
| `environment.background_color` | display color of rays that hit nothing without a background map | 3 numbers | `(0.0, 0.0, 0.0)` |  |
| `reflections.enabled` | one reflected ray on smooth surfaces | `True`, `False` | `True` |  |
| `reflections.max_roughness` | perceptual roughness above which no reflection ray is traced | in [0, 1] | `0.5` |  |
| `reflections.shadows` | which lights cast shadows inside reflections: directional ones or none | `'off'`, `'sun'` | `'sun'` |  |
| `reflections.max_exact` | lights shaded in full at a reflected point; the rest add no highlight | in [1, 8] or `None` (every light) | `2` |  |
| `transparency.enabled` | see-through surfaces; `'auto'`: when the scene has some | `True`, `False` or `'auto'` | `'auto'` |  |
| `transparency.max_layers` | surfaces a camera ray lights; the ones between them only tint it | at least 1 | `4` | bakes the indirect light again |
| `gi.enabled` | indirect light from a grid of probes | `True`, `False` | `True` | bakes the indirect light again |
| `gi.spacing` | distance between probes [m]; `None`: chosen from the scene | positive and finite or `None` | `None` | bakes the indirect light again |
| `gi.max_probes` | probes at most; the spacing grows to fit | at least 1 | `32768` | bakes the indirect light again |
| `gi.bounds` | the box that the probes cover, two corners; `None`: the fixed scenery | 2 corners or `None` | `None` | bakes the indirect light again |
| `gi.rays` | rays per probe per update | in [1, 16384] | `1024` | bakes the indirect light again |
| `gi.update_every` | 0: baked once; N: one more update every N renders | at least 0 | `0` |  |
| `gi.bake_updates` | bounces of the initial bake | at least 1 | `8` | bakes the indirect light again |
| `gi.relight` | when a world whose lights or materials changed is baked again | `'on_change'`, `'on_request'` | `'on_change'` |  |
| `openpbr.diffuse_roughness` | rough diffuse surfaces (EON) instead of Lambert; `'auto'`: when a material asks for it | `True`, `False` or `'auto'` | `'auto'` |  |
| `openpbr.layers` | anisotropy, fuzz, coat and detail normals; `'auto'`: the ones that a material uses | `'auto'`, `False` | `'auto'` |  |
| `surfaces.textures` | sample material textures | `True`, `False` or `'auto'` | `'auto'` |  |
| `surfaces.backface_culling` | drop hits whose normal faces away from the ray | `True`, `False` | `True` |  |
| `surfaces.anisotropy` | texture samples at grazing angles, at most | in [1, 16] | `4` |  |
| `surfaces.shading` | `'pbr'`, or `'unlit'`: the base colour as it is | `'pbr'`, `'unlit'` | `'pbr'` |  |
| `surfaces.foliage_mip_coverage` | how much far cut-out leaves are kept from thinning; 0: off | in [0.0, 4.0] | `0.0` |  |
| `post.tone_mapper` | the curve from light to display colours | `'pbr_neutral'`, `'aces'`, `'clamp'`, `'aces_rtx'`, `'agx'` | `'pbr_neutral'` |  |
| `post.bloom_strength` | additive HDR bloom intensity before tone mapping | in [0, 4] | `0.0` |  |
| `post.bloom_threshold` | exposed linear HDR luminance threshold for bloom extraction | at least 0 and finite | `1.6` |  |
| `post.bloom_knee` | soft-knee transition width as a fraction of `bloom_threshold` | in [0, 1] | `0.2` |  |
| `post.dof_aperture` | thin-lens aperture radius [m] of the ray-traced depth of field | at least 0 and finite | `0.0` | in place |
| `post.dof_focus_distance` | focal plane distance [m] of the depth of field | positive and finite | `2.0` | in place |
| `atmosphere.color` | display color of a fully fogged pixel | 3 numbers | `(0.5, 0.5, 0.5)` | in place |
| `atmosphere.start` | distance where the linear fog starts [m] | at least 0 and finite | `0.0` | in place |
| `atmosphere.end` | distance where the linear fog is opaque [m] | at least 0 and finite | `0.0` | in place |
| `atmosphere.haze` | extinction coefficient of the exponential haze [1/m] | at least 0 and finite | `0.0` | in place |
| `atmosphere.height_falloff` | vertical exponential decay rate [1/m] of the haze density above `base_height` | at least 0 and finite | `0.0` |  |
| `atmosphere.base_height` | world Z altitude [m] where the exponential height haze equals `haze` | finite | `0.0` |  |
| `exposure.mode` | measured from the image, or set by `ev100` | `'auto'`, `'manual'` | `'auto'` |  |
| `exposure.ev100` | the manual exposure value | finite | `14.96578428466209` | in place |
| `exposure.metering` | which pixels count: all, the middle more, or a disc in the middle | `'average'`, `'center'`, `'spot'` | `'average'` |  |
| `exposure.key` | exposed luminance of the metered mean | positive and finite | `0.18` |  |
| `exposure.compensation` | exposure compensation [EV] | finite | `0.0` |  |
| `exposure.min_ev` | lowest exposure value that metering may give | finite | `-6.0` |  |
| `exposure.max_ev` | highest exposure value that metering may give | finite | `20.0` |  |
| `exposure.adaptation` | measured once and kept, followed smoothly, or measured anew on every frame | `'locked'`, `'continuous'`, `'per_frame'` | `'locked'` |  |
| `exposure.frame_time` | time between two renders [s] | positive and finite | `0.03333333333333333` |  |
| `grading.kelvin` | white balance, the colour temperature [K] | in [1000, 40000] | `6504.0` | in place |
| `grading.tint` | white balance, between green and magenta | in [-1, 1] | `0.0` | in place |
| `grading.lift` | added to the dark tones, per channel | 3 numbers | `(0.0, 0.0, 0.0)` | in place |
| `grading.gamma` | curve of the middle tones, per channel, above 0 | 3 numbers | `(1.0, 1.0, 1.0)` | in place |
| `grading.gain` | scale of the bright tones, per channel | 3 numbers | `(1.0, 1.0, 1.0)` | in place |
| `grading.saturation` | strength of the colours; 0: grey | in [0, 4] | `1.0` | in place |
| `grading.lut` | a colour table by name, or the path of a `.cube` file | text or `None` | `None` | in place |
| `grading.lut_strength` | blend strength of the post-display 3D LUT | in [0.0, 1.0] | `1.0` | in place |
| `grading.lut_input_space` | input space for the 3D LUT | `'display'`, `'log_hdr'` | `'display'` |  |
| `sensor.rolling_shutter` | row readout time over the frame interval | in [0, 1] | `0.0` |  |
| `sensor.motion_blur` | exposure time over the frame interval | in [0, 1] | `0.0` |  |
| `sensor.vignette` | darkening towards the corners: a1, a2, a3 of 1 + a1 r^2 + a2 r^4 + a3 r^6 | 3 numbers | `(0.0, 0.0, 0.0)` | in place |
| `sensor.noise` | shot and read noise on | `True`, `False` | `False` |  |
| `sensor.full_well` | photo-electrons at display white | positive and finite | `4000.0` | in place |
| `sensor.read_noise` | read noise [electrons rms] | at least 0 and finite | `3.0` | in place |
| `sensor.bits` | ADC bit depth of the linear signal, 0 or 1-16 | in [0, 16] | `0` |  |
| `sensor.response` | the response curve: toe, shoulder, centre, gamma | 4 numbers | `(1.0, 1.0, 0.5, 1.0)` | in place |
| `sensor.aberration` | relative magnification difference of red / blue at the image edge | in [0, 0.1] | `0.0` | in place |
| `sensor.depth` | the kind of depth camera to imitate | `'off'`, `'stereo'`, `'range'` | `'off'` |  |
| `sensor.baseline` | stereo baseline [m] | positive and finite | `0.05` |  |
| `sensor.disparity_noise` | disparity noise [pixels rms] | at least 0 and finite | `0.08` |  |
| `sensor.disparity_step` | disparity quantum [pixels] | at least 0 and finite | `0.03125` |  |
| `sensor.range_noise` | noise of the range camera: sigma0 [m], z0 [m], k [1/m] | 3 numbers | `(0.0012, 0.4, 0.0019)` |  |
| `sensor.min_depth` | nearest valid depth [m] | at least 0 and finite | `0.1` |  |
| `sensor.max_depth` | farthest valid depth [m] | positive | `10.0` |  |
| `sensor.dropout` | probability that a valid pixel is dropped | in [0, 1] | `0.0` |  |
| `sensor.edge_dropout` | probability that an edge pixel is dropped | in [0, 1] | `0.0` |  |
| `sensor.edge_threshold` | relative depth jump to a 4-neighbour that makes an edge pixel | positive and finite | `0.05` |  |
| `sensor.ray_rolling_shutter` | trace each row from its own camera pose instead of warping the image | `True`, `False` | `False` |  |
| `sensor.prnu_sigma` | photo-response non-uniformity | in [0, 0.5] | `0.0` |  |
| `sensor.dsnu_sigma` | dark-signal non-uniformity | in [0, 0.5] | `0.0` |  |
| `sensor.bayer` | Bayer colour-filter-array mosaic + 5x5 Malvar-He-Cutler demosaic pattern | `'off'`, `'rggb'`, `'bggr'`, `'grbg'`, `'gbrg'` | `'off'` |  |
| `sensor.jpeg_quality` | quality of the JPEG artefacts to add; 0: none | in [0, 100] | `0` |  |
| `performance.traversal` | Warp's own tracer, or OptiX; `'auto'`: OptiX on GPUs with RT cores | `'auto'`, `'software'`, `'optix'` | `'auto'` |  |
| `performance.rebuild_every` | rebuild the scene acceleration structures from the current poses every this many frames | at least 0 | `64` |  |
<!-- settings-table:end -->

</details>
