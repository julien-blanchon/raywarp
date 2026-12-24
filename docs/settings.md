# Settings and presets

Choose a preset, then change the fields you care about. `rw.RenderSettings` holds every option of the renderer, in groups
such as `shadows` or `gi`, and is the same for every simulator and file format.

```python
import raywarp as rw

s = rw.RenderSettings()  # the defaults
s = s.replace(rw.FAST)  # a preset over them
s = s.replace({"shadows.samples": 2, "outputs": rw.Outputs.of("rgb", "depth")})  # then any field
print(rw.RenderSettings().diff(s))  # what differs from the defaults
```

Pass them as `rw.Renderer(..., settings=s)`. `replace` returns a new object; to change a renderer that already runs, use
[`r.update_settings`](#change-settings-while-running).

A wrong name or value raises an error that says what to change. So does a value that has no effect, such as
`exposure.ev100` while exposure is automatic. `print(r.explain())` shows what is active and why.

## Presets

| | use it for |
| --- | --- |
| `rw.FAST` | training on many small images. Add back what the policy has to see, for example `"reflections.enabled": True` for mirrors. |
| `rw.BALANCED` | most uses. This is the default: `rw.RenderSettings()` is the same. |
| `rw.QUALITY` | still images, video and datasets: soft shadows, slight bloom, softer highlights |

For depth or labels without colour, any preset will do: nothing is shaded.

<p align="center"><img src="images/presets.webp" alt="The same workshop with FAST, BALANCED and QUALITY" width="100%"></p>

From left to right: `FAST`, `BALANCED`, `QUALITY`.

A preset is a plain dict from `"group.field"` to a value, so your own is one too:

```python
mine = {**rw.QUALITY, "post.tone_mapper": "pbr_neutral", "post.bloom_strength": 0.0}
s = rw.RenderSettings().replace(mine)
assert rw.RenderSettings().replace(rw.BALANCED) == rw.RenderSettings()  # BALANCED is the default
```

The fields in which the presets differ:

| | `rw.FAST` | `rw.BALANCED` | `rw.QUALITY` |
| --- | --- | --- | --- |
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

## What each group does

| to change | group |
| --- | --- |
| smooth edges, trails behind moving things, resolution | [`aa`](#smooth-edges-aa) |
| shadows | [`shadows`](#shadows-shadows) |
| how many lights count, constant fill, contact shadows | [`lighting`](#lights-lighting) |
| light that bounces | [`gi`](#indirect-light-gi) |
| mirrors, glass, the sky, fog | [`reflections`, `transparency`, `environment`, `atmosphere`](#reflections-glass-sky-fog) |
| brightness and colours of the final image | [`exposure`, `post`, `grading`](#brightness-and-colour-exposure-post-grading) |
| camera noise, blur, depth errors | `sensor`, see [cameras](cameras.md#camera-and-depth-noise) |
| which images are written | `outputs`, see [cameras](cameras.md#outputs) |
| plain colours without light, texture sharpness | [`surfaces`, `openpbr`](#surfaces-surfaces-openpbr) |
| the ray tracer | [`performance`](#the-tracer-performance) |

### Smooth edges: `aa`

| value | effect |
| --- | --- |
| `mode="taa"` | The temporal filter: one ray per pixel, at a slightly different place each frame, averaged over time. Smooth edges at the price of one ray, but it needs a few frames to settle after a reset, and moving things can leave a faint trail. |
| `mode="none"` | Every frame stands alone. Add `spp=2` for smooth edges with 2 x 2 rays per pixel. |
| `scale` below 1 | Traces a smaller image and builds the full-size one from several frames. |

**When `scale` helps.** `scale=0.67` traces less than half of the pixels, which saves time with many worlds or a high
resolution ([measurements](performance.md#benchmarks)). One small image gains little. The price:
things in motion are softer, moving shadows leave more faint outlines, and wires and slats thinner than a pixel sparkle
more.

`scale` needs `mode="taa"` and a value of at least 0.66. It applies to `rgb`, `hdr` and `luminance`; depth, labels and
normals keep the full resolution. `motion`, `direct`, `indirect`, `shadow`, motion blur and decals need `scale=1` and
raise otherwise.

### Shadows: `shadows`

| field | effect |
| --- | --- |
| `max_casters` | how many lights get shadow rays at each point, the strongest first. The shadows of the others are estimated. |
| `samples` | shadow rays per light. More than 1 gives large lights soft shadows. |
| `filter="penumbra"` | smooths soft shadows in the image, so that 1 or 2 `samples` are enough. It raises with more samples, or with `aa.spp` above 1. |
| `translucent` | what glass does to light: `"transmittance"` tints it, `"clear"` lets it pass, `"off"` blocks it |

`QUALITY` uses the filter. For more samples instead, set both:
`{**rw.QUALITY, "shadows.samples": 8, "shadows.filter": "off"}`.

### Lights: `lighting`

`max_exact` says how many lights are shaded in full at each point:

| lights in the scene | what happens at each point |
| --- | --- |
| up to 4 | every light is shaded in full, with its shadow |
| 5 and more | the `max_exact` strongest are shaded in full, the others in a simpler form without highlights |
| 17 and more | the same, and a stored grid says which lights the point can see |

Only lights shaded in full get shadow rays, so a `shadows.max_casters` above `max_exact` adds nothing.

With more lights than `max_exact`, a large light whose centre lies behind a surface is left out there,
even where a part of it still shines on that surface. `max_exact=None` shades every light in full.

| field | effect |
| --- | --- |
| `area_lights` | `"ltc"` shades lights with their real size, `"point"` as points |
| `fill` | adds a little constant light everywhere, at most 0.1 |
| `contact_ao` | darkens the indirect light close to moving objects, so that they seem to touch the ground. 0 turns it off, 1 takes away all the light they block. The default is 0.5, because lit objects also send some light back ([what it costs](performance.md#what-contact-shadows-cost)). |

### Indirect light: `gi`

raywarp bakes a grid of light probes from the fixed scenery on the first render and reads it afterwards, so indirect
light adds no rays per frame. Moving objects receive this light but do not change it.

- Turn it off (`gi.enabled=False`) for open outdoor scenes, where little light bounces.
- `gi.update_every=N` refines the stored light every N renders. The refinement stays when you set it back to 0.
- When lights or materials differ per world, see [randomisation](domain_randomisation.md#indirect-light).

### Reflections, glass, sky, fog

| group | effect |
| --- | --- |
| `reflections` | one reflected ray on surfaces smoother than `max_roughness` |
| `transparency` | glass and other see-through surfaces. Up to `max_layers` surfaces along a ray are lit; the ones beyond only tint it. With `enabled=False` clear glass is not there at all ([what else changes](performance.md#turn-off-what-you-do-not-need)). |
| `environment` | the sky: whether it lights the scene (`enabled`) and whether it shows as the background (`background`, else `background_color`) |
| `atmosphere` | fog between `start` and `end`, exponential `haze`, and haze that thins with height (`height_falloff`) |

### Brightness and colour: `exposure`, `post`, `grading`

| field | effect |
| --- | --- |
| `exposure.mode` | `"auto"` measures each camera's image. `"manual"` uses `ev100`, as on a camera ([units](scenes.md#units-and-exposure)). |
| `exposure.adaptation` | `"locked"` measures the first frame and keeps the value until `reset_worlds`; `"continuous"` follows the scene |
| `exposure.compensation` | brighter or darker, in stops: 1 is twice as bright |
| `post.tone_mapper` | turns linear light into display colours. `"pbr_neutral"` keeps the colours of objects, `"agx"` is softer in the highlights; also `"aces"`, `"aces_rtx"`, `"clamp"`. |
| `post.bloom_strength` | glow around bright spots |
| `post.dof_aperture` | above 0: depth of field, sharp at `dof_focus_distance` |
| `grading` | white balance (`kelvin`, `tint`), `lift`, `gamma`, `gain`, `saturation` |
| `grading.lut` | a colour table: a `.cube` file or a name such as `"warm"` or `"filmic"`. `Renderer.set_lut` changes it on a live renderer and accepts one table per world. |

### Surfaces: `surfaces`, `openpbr`

`surfaces.shading="unlit"` shows plain colours without any light, the fastest colour image. `surfaces.anisotropy` keeps
textures sharp at low angles. `openpbr.layers=False` leaves out brushed metal, cloth sheen and the finer look of a clear
coat.

### The tracer: `performance`

These fields change the speed, not the image. `traversal` picks the tracer
([which GPU runs what](install.md#which-gpu-runs-what)). `scene_compile` compiles the programs for one scene, for long
runs ([performance](performance.md#compile-for-one-scene)).

## Change settings while running

```python
b = rw.SceneBuilder()
b.add_instance("sphere", size=(0.5, 0.0, 0.0))
r = rw.Renderer(rw.upload(b.build(), "cpu"), nworld=1, cameras=[rw.CameraSpec()], resolution=(32, 24))
r.update_settings({"exposure.compensation": 0.5, "reflections.enabled": False})
```

A change takes effect on the next frame. The last column of the [table below](#all-fields) says when it costs more:

| the table says | meaning |
| --- | --- |
| bakes the indirect light, or builds the light grid, again | the next frame takes longer. Switches of the light itself, such as `lighting.emissive_lights`, do this too. |
| in place | a graph from [`r.capture`](robotics.md#physics-and-rendering-in-one-graph) follows the change, unless it turns an effect on or off |
| nothing | usually no extra work, but a captured graph raises and has to be captured again |

An effect that you turn off with its own switch keeps its other values: `shadows.samples` stays while
`shadows.enabled=False`.

## Same input, same image

Two renders with the same `seed` give the same 8-bit image, and a world that was just reset renders like a new one.
`hdr` is equal up to float rounding, because the GPU adds up the reflections of a pixel in any order.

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

`rw.formats.usd.settings(stage)` reads the render settings that Omniverse stored in a USD file and returns
`RenderSettings`. Loading a file never applies them on its own.

## All fields

This table is generated from the code. [Change settings while running](#change-settings-while-running) explains the last
column.

<details><summary>Every setting: meaning, allowed values, default</summary>

<!-- settings-table:begin (generated by tools/settings_table.py from RenderSettings.fields_table(); do not edit) -->
| setting | meaning | values | default | a change |
| --- | --- | --- | --- | --- |
| `outputs.rgb` | the display colour | `ColorOutput` or `None` | `ColorOutput(channels=4, dtype='uint8', planar=False, alpha=False)` |  |
| `outputs.depth` | depth of the first hit | `DepthOutput` or `None` | `None` |  |
| `outputs.seg` | instance segment id of the first hit, -1 on a miss | `IdOutput` or `None` | `None` |  |
| `outputs.semantic` | semantic class id of the first hit, 0 on a miss, 1 unlabeled | `IdOutput` or `None` | `None` |  |
| `outputs.hdr` | linear radiance before exposure and tone mapping, averaged like rgb | `FloatOutput` or `None` | `None` |  |
| `outputs.albedo` | base colour of the first hit | `FloatOutput` or `None` | `None` |  |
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
| `outputs.luminance` | luminance of the display colour | `LuminanceOutput` or `None` | `None` |  |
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
| `lighting.camera_light` | a light that shines from the camera, without shadows | `True`, `False` or `'auto'` | `'auto'` |  |
| `lighting.fill` | a little constant light on every surface, as a share of display white | in [0, 0.1] | `0.0` |  |
| `lighting.fill_color` | colour of `fill`, linear RGB | 3 numbers | `(1.0, 1.0, 1.0)` |  |
| `lighting.emissive_lights` | glowing panels, tubes and balls also light the scene | `True`, `False` | `True` |  |
| `lighting.max_exact` | lights shaded in full at a point, the strongest first | in [1, 8] or `None` (every light) | `8` |  |
| `lighting.visible_lights` | the camera sees the shape of lights with `Light.visible_in_primary_ray=True` | `True`, `False` | `True` |  |
| `lighting.contact_ao` | how much moving objects darken the indirect light close to them | in [0, 1] | `0.5` |  |
| `lighting.multi_bounce_ao` | brighten dark corners by the light that bounces more than once in them | `True`, `False` | `True` |  |
| `lighting.directional_specular_ao` | darken reflections of the sky by the direction it is blocked from | `True`, `False` | `True` |  |
| `environment.enabled` | light from the scene's environment maps | `True`, `False` or `'auto'` | `'auto'` |  |
| `environment.background` | rays that hit nothing show the environment map | `True`, `False` | `True` |  |
| `environment.background_color` | display colour of rays that hit nothing without a background map | 3 numbers | `(0.0, 0.0, 0.0)` |  |
| `reflections.enabled` | one reflected ray on smooth surfaces | `True`, `False` | `True` |  |
| `reflections.max_roughness` | surfaces rougher than this get no reflected ray | in [0, 1] | `0.5` |  |
| `reflections.shadows` | which lights cast shadows inside reflections: directional ones or none | `'off'`, `'sun'` | `'sun'` |  |
| `reflections.max_exact` | lights shaded in full at a reflected point; the rest add no highlight | in [1, 8] or `None` (every light) | `2` |  |
| `transparency.enabled` | see-through surfaces; `'auto'`: when the scene has some | `True`, `False` or `'auto'` | `'auto'` | bakes the indirect light and builds the light grid again |
| `transparency.max_layers` | surfaces a camera ray lights; the ones between them only tint it | at least 1 | `4` | bakes the indirect light again |
| `gi.enabled` | indirect light from a grid of probes | `True`, `False` | `True` | bakes the indirect light again |
| `gi.spacing` | distance between probes [m]; `None`: chosen from the scene | positive and finite or `None` | `None` | bakes the indirect light again |
| `gi.max_probes` | probes at most; the spacing grows to fit | at least 1 | `32768` | bakes the indirect light again |
| `gi.bounds` | the box that the probes cover, two corners; `None`: the fixed scenery | 2 corners or `None` | `None` | bakes the indirect light again |
| `gi.rays` | rays per probe per update | in [1, 16384] | `1024` | bakes the indirect light again |
| `gi.update_every` | 0: baked once; N: one more update every N renders | at least 0 | `0` |  |
| `gi.bake_updates` | bounces of the initial bake | at least 1 | `8` | bakes the indirect light again |
| `gi.relight` | when a world whose lights or materials changed is baked again | `'on_change'`, `'on_request'` | `'on_change'` |  |
| `openpbr.diffuse_roughness` | rough matte surfaces, such as plaster, look flatter; `'auto'`: when a material asks for it | `True`, `False` or `'auto'` | `'auto'` |  |
| `openpbr.layers` | anisotropy, fuzz, coat and detail normals; `'auto'`: the ones that a material uses | `'auto'`, `False` | `'auto'` |  |
| `surfaces.textures` | sample material textures | `True`, `False` or `'auto'` | `'auto'` |  |
| `surfaces.backface_culling` | drop hits whose normal faces away from the ray | `True`, `False` | `True` |  |
| `surfaces.anisotropy` | texture samples at grazing angles, at most | in [1, 16] | `4` |  |
| `surfaces.shading` | `'pbr'`, or `'unlit'`: the base colour as it is | `'pbr'`, `'unlit'` | `'pbr'` |  |
| `surfaces.foliage_mip_coverage` | how much far cut-out leaves are kept from thinning; 0: off | in [0.0, 4.0] | `0.0` |  |
| `post.tone_mapper` | the curve from light to display colours | `'pbr_neutral'`, `'aces'`, `'clamp'`, `'aces_rtx'`, `'agx'` | `'pbr_neutral'` |  |
| `post.bloom_strength` | strength of the glow around bright spots, added before tone mapping | in [0, 4] | `0.0` |  |
| `post.bloom_threshold` | brightness from which a spot glows, in linear light after exposure | at least 0 and finite | `1.6` |  |
| `post.bloom_knee` | how gradually the glow sets in, as a fraction of `bloom_threshold` | in [0, 1] | `0.2` |  |
| `post.dof_aperture` | thin-lens aperture radius [m] of the ray-traced depth of field | at least 0 and finite | `0.0` | in place |
| `post.dof_focus_distance` | focal plane distance [m] of the depth of field | positive and finite | `2.0` | in place |
| `atmosphere.color` | display colour of a pixel fully in fog | 3 numbers | `(0.5, 0.5, 0.5)` | in place |
| `atmosphere.start` | distance where the linear fog starts [m] | at least 0 and finite | `0.0` | in place |
| `atmosphere.end` | distance where the linear fog is opaque [m] | at least 0 and finite | `0.0` | in place |
| `atmosphere.haze` | how fast the haze thickens with distance [1/m] | at least 0 and finite | `0.0` | in place |
| `atmosphere.height_falloff` | how fast the haze thins above `base_height` [1/m] | at least 0 and finite | `0.0` |  |
| `atmosphere.base_height` | height [m] at which the haze is as strong as `haze` says | finite | `0.0` |  |
| `exposure.mode` | measured from the image, or set by `ev100` | `'auto'`, `'manual'` | `'auto'` |  |
| `exposure.ev100` | the manual exposure value | finite | `14.96578428466209` | in place |
| `exposure.metering` | which pixels count: all, the middle more, or a disc in the middle | `'average'`, `'center'`, `'spot'` | `'average'` |  |
| `exposure.key` | brightness that the measured average gets in the image, in linear light | positive and finite | `0.18` |  |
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
| `grading.lut_strength` | how strongly the colour table `lut` applies | in [0.0, 1.0] | `1.0` | in place |
| `grading.lut_input_space` | whether `lut` reads the finished display colours or the light before them | `'display'`, `'log_hdr'` | `'display'` |  |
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
| `sensor.disparity_step` | smallest step between two measured disparities [pixels] | at least 0 and finite | `0.03125` |  |
| `sensor.range_noise` | noise of the range camera: sigma0 [m], z0 [m], k [1/m] | 3 numbers | `(0.0012, 0.4, 0.0019)` |  |
| `sensor.min_depth` | nearest valid depth [m] | at least 0 and finite | `0.1` |  |
| `sensor.max_depth` | farthest valid depth [m] | positive | `10.0` |  |
| `sensor.dropout` | probability that a valid pixel is dropped | in [0, 1] | `0.0` |  |
| `sensor.edge_dropout` | probability that an edge pixel is dropped | in [0, 1] | `0.0` |  |
| `sensor.edge_threshold` | relative depth jump to a 4-neighbour that makes an edge pixel | positive and finite | `0.05` |  |
| `sensor.ray_rolling_shutter` | trace each row from its own camera pose instead of warping the image | `True`, `False` | `False` |  |
| `sensor.prnu_sigma` | how much the sensitivity differs between pixels, the same in every frame | in [0, 0.5] | `0.0` |  |
| `sensor.dsnu_sigma` | how much the dark level differs between pixels, the same in every frame (dark-signal non-uniformity | in [0, 0.5] | `0.0` |  |
| `sensor.bayer` | imitate a sensor with one colour per pixel, in this pattern | `'off'`, `'rggb'`, `'bggr'`, `'grbg'`, `'gbrg'` | `'off'` |  |
| `sensor.jpeg_quality` | quality of the JPEG artefacts to add; 0: none | in [0, 100] | `0` |  |
| `performance.traversal` | raywarp's software tracer, or OptiX; `'auto'`: OptiX on GPUs with RT cores | `'auto'`, `'software'`, `'optix'` | `'auto'` |  |
| `performance.rebuild_every` | build the structures that rays are traced against anew every this many frames, from the current poses | at least 0 | `64` |  |
| `performance.scene_compile` | compile the pixel programs for this one scene, instead of running the ready-made versions | `True`, `False` | `False` |  |
<!-- settings-table:end -->

</details>
