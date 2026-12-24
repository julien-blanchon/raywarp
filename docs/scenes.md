# Scenes and formats

A scene is loaded or built on the host as an `rw.Scene`, then uploaded to the device as an
`rw.GpuScene`. Every source ends up in the same form: metres, z up, and
[OpenPBR](https://academysoftwarefoundation.github.io/OpenPBR/) materials.

| source | load and upload | only the host scene, to inspect or edit |
| --- | --- | --- |
| USD (`.usd`, `.usda`, `.usdc`, `.usdz`) | `rw.formats.usd.scene(path)` | `rw.formats.usd.load(path)` |
| glTF 2.0 (`.gltf`, `.glb`) | `rw.formats.gltf.scene(path)` | `rw.formats.gltf.load(path)` |
| MuJoCo model (MJCF) | `rw.integrations.mujoco.scene(mjm, m)` | |
| Newton model | `rw.integrations.newton.scene(model)` | `rw.integrations.newton.load(model)` |
| `.rayw`, raywarp's own file | `rw.upload(rw.Scene.load(path))` | `rw.Scene.load(path)` |
| Python | `rw.upload(builder.build())` | `rw.SceneBuilder()` |

Import the module you use, for example `import raywarp.formats.usd`.

USD and glTF scenes are converted once and kept in the cache as `.rayw` files. They are converted
again when the file, or a file it refers to, changes. `cache=None` skips the cache, `cache="dir"` puts it elsewhere.
MuJoCo reads its files itself and compares them by whole seconds: a program that edits a mesh or texture and loads the
model again within a second calls `mujoco.mj_clearCache(mujoco.mj_getCache())` first.

## Build a scene in Python

```python
import numpy as np

import raywarp as rw

b = rw.SceneBuilder()
floor = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.6))
gold = b.add_material(rw.Material(base_color=(1.0, 0.77, 0.34), base_metalness=1.0, specular_roughness=0.3))


def at(x: float, y: float, z: float) -> np.ndarray:
  """A 3 x 4 transform: no rotation, moved to (x, y, z)."""
  return np.c_[np.eye(3), [x, y, z]]


b.add_instance("box", size=(3.0, 3.0, 0.05), material=floor, xform=at(0, 0, -0.05), path="floor")  # half sizes
b.add_instance("sphere", size=(0.3, 0.0, 0.0), material=gold, xform=at(0, 0, 0.3), path="ball")
b.add_light(rw.Light.point((1.0, -1.0, 2.0), intensity=80.0, radius=0.05))
b.add_camera("cam", rw.scene.Camera(xform=np.c_[[[1, 0, 0], [0, 0.34, -0.94], [0, 0.94, 0.34]], [0, -3, 1.2]]))
host = b.build()  # b.build("scene.rayw") also writes the file

r = rw.Renderer(rw.upload(host), nworld=1, cameras=None, resolution=(64, 48))
rgb = r.render().rgb
```

## The load report

Every scene has a `report`. Read it first when something is missing.

```python
print(host.report)  # counts, what was dropped or approximated (with an example of each), timings
assert not host.report.dropped
```

A file that a scene names but that does not exist is an error that lists all of them. So is an image that cannot be
read, and a Newton shape that raywarp does not draw (a Gaussian splat). Pass `rw.SceneOptions(missing_files="report")` to
load the scene without them: `report.missing`, `report.unreadable` and `report.dropped` list them, and such an image is
grey.

## Light a scene

Every loader takes `lighting=rw.Lighting(...)`. It adds to the lights of the file.

| argument | what it adds |
| --- | --- |
| `lights=[...]` | `rw.Light`s, see below |
| `envmap=` | an environment map: a `.hdr` or `.exr` path, or a float array of linear radiance, shape (height, 2 x height, 3) |
| `envmap_intensity=`, `envmap_rotation=` | its brightness, and a turn about the vertical in degrees |
| `ambient=` | constant light, used while no environment map lights the scene (none, or `environment.enabled=False`) |
| `headlight=rw.Headlight(...)` | a light at the camera |

`rw.Lighting.studio()` is a ready-made rig: a sky, a key light with shadows and a fill light. It makes
any scene readable. `studio(replace=True)` drops the lights of the file, `up="y"` is for y-up Newton models.

```python
sky = np.ones((32, 64, 3), np.float32)  # row 0 is straight up
sky[16:] *= 0.3  # a darker ground
lit = host.with_lighting(rw.Lighting(envmap=sky, lights=[rw.Light.sun((0.3, 0.2, -1.0))]))  # a new scene
studio = host.with_lighting(rw.Lighting.studio(replace=True))
r = rw.Renderer(rw.upload(lit), nworld=1, cameras=None, resolution=(64, 48))
rgb = r.render().rgb
```

The sun of a sunny environment map is cut out and lit as a directional light, so that it casts sharp
shadows. `rw.SceneOptions(env_sun=False)` turns this off. `env_lobes=4` does the same for up to four
bright areas, such as studio softboxes.

### Kinds of light

| light | intensity |
| --- | --- |
| `Light.sun(direction, illuminance=)` | lux |
| `Light.point(position, intensity= or power=, radius=)` | candela, or lumens |
| `Light.spot(position, direction, cone_angle=, ...)` | candela, or lumens |
| `Light.sphere`, `Light.rect`, `Light.disk`, `Light.tube` | radiance in nits |

Point and spot lights take an IES profile (`ies=rw.scene.Ies(path)`). Objects with an emissive
material light the scene as well: raywarp fits lights to glowing panels, bulbs and tubes. Lights do
not take textures; use an emissive material to show a picture.

### MuJoCo models

A MuJoCo model keeps its own lights, so extra ones are added to the `MjSpec` before it is compiled:

```python
import mujoco
import mujoco_warp as mjw

import raywarp.integrations.mujoco

spec = mujoco.MjSpec.from_string("""
<mujoco><worldbody>
  <geom type="plane" size="3 3 0.1"/><geom type="sphere" pos="0 0 0.3" size="0.3"/>
  <camera name="front" pos="0 -2.5 1.2" xyaxes="1 0 0 0 0.45 0.9"/>
</worldbody></mujoco>""")
rest = rw.integrations.mujoco.add_lights(spec, rw.Lighting.studio())  # adds the lights, returns the sky
mjm = spec.compile()
m, d = mjw.put_model(mjm), mjw.make_data(mjm, nworld=1)
mjw.forward(m, d)
scene = rw.integrations.mujoco.scene(mjm, m, lighting=rest)
rgb = rw.Renderer(scene, nworld=1, cameras=["front"], resolution=(64, 48)).render(d).rgb
```

## Units and exposure

Lights are either physical (lux, candela, nits) or display-relative. A light without an intensity
is display-relative: a white surface under it shows as white at the default exposure. The ambient,
the headlight and an environment map without `envmap_intensity` are display-relative too.

Automatic exposure, the default, handles both. The one thing to avoid is mixing them: a physical
sky of a few nits beside a display-relative sun leaves every shadow black. raywarp warns about this.

With `exposure.mode="manual"`, `exposure.ev100` works as on a camera: about 15 for a sunny day,
and each step down doubles the brightness. The `hdr` output holds the linear radiance before
exposure.

## Materials

`rw.Material` has the main OpenPBR inputs, with the names and defaults of the specification. Less
common ones are in `extras=rw.scene.OpenPbrExtras(...)`: fuzz, coat colour, anisotropy, absorption depth. Settings
that OpenPBR does not have, such as alpha cut-outs, are in `ext=rw.scene.RaywarpExt(...)`.

```python
b = rw.SceneBuilder()
y, x = np.mgrid[0:64, 0:64]
checker = np.where((x // 8 + y // 8) % 2 == 0, 220, 40).astype(np.uint8)
image = b.add_texture(np.stack([checker] * 3 + [np.full_like(checker, 255)], -1))  # RGBA, sRGB
tiles = rw.Material(base_color=(1.0, 1.0, 1.0)).with_texture(rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(image))
glass = rw.Material(transmission_weight=1.0, specular_roughness=0.0)
b.add_instance("box", size=(1.0, 1.0, 0.05), material=b.add_material(tiles))
b.add_instance("sphere", size=(0.3, 0.0, 0.0), material=b.add_material(glass), xform=at(0, 0, 0.4))
host = b.build()
```

- Solid glass bends light, tints it with depth, and can contain a liquid.
- Not rendered: subsurface scattering, thin-film colours, dispersion, scattering inside glass.
  The loaders replace subsurface scattering with a plain colour and report it.
- Normal maps point up in +y, as in glTF and Blender. For DirectX maps, flip them with
  `rw.scene.model.normal_map.scale_xy(ref, rw.scene.model.normal_map.Y_DOWN)`.
- `Material(displacement=rw.scene.Displacement(amount=...))` refines the mesh and moves its vertices when the scene is built.

<p align="center"><img src="images/materials.webp" alt="Test tubes, flasks with coloured liquids and a metal tool box" width="100%"></p>

Solid glass with liquids, brushed metal, leather and brick, with `rw.QUALITY`.

<details><summary>Every OpenPBR input and how it is rendered</summary>

<!-- openpbr-inputs:begin (generated by tools/settings_table.py; do not edit) -->
| input | in | default | status | rendered as |
| --- | --- | --- | --- | --- |
| `base_weight` | `Material` | `1.0` | supported | multiplies the base color |
| `base_color` | `Material` | `(0.8, 0.8, 0.8)` | supported | the Lambert base color |
| `base_diffuse_roughness` | `extras` | `0.0` | approximated | constant/textured EON with sampled area/environment; existing specular/coat coupling and probe GI; transmission combinations unsupported; shared material UV transform |
| `base_metalness` | `Material` | `0.0` | supported | a linear mix of metal and dielectric |
| `specular_weight` | `Material` | `1.0` | approximated | weighted dielectric F0 with index-match zero; whole metal lobe scaled; Schlick and mixed-metal compensation approximate |
| `specular_color` | `Material` | `(1.0, 1.0, 1.0)` | supported | dielectric F0 tint and metallic F82 edge tint |
| `specular_roughness` | `Material` | `0.3` | supported | GGX alpha = r^2, roughened under an OpenPBR coat |
| `specular_ior` | `Material` | `1.5` | supported | F0 (the ratio to `coat_ior` under an OpenPBR coat), Schlick Fresnel |
| `specular_roughness_anisotropy` | `extras` | `0.0` | supported | anisotropic GGX D / Smith V (alpha_t = r^2 sqrt(2 / (1 + (1 - a)^2)), alpha_b = (1 - a) alpha_t) along the mesh's UV tangent (generated per vertex) or the primitive's, turned by `ext.anisotropy_rotation`; bent-normal image-based lighting, anisotropic reflection rays; area lights approximate it with the bent normal |
| `transmission_weight` | `Material` | `0.0` | approximated | a specular-only see-through layer; a solid (weight 1, not thin-walled) bends camera rays (Snell, total internal reflection), shadow and reflection rays pass it straight |
| `transmission_color` | `Material` | `(1.0, 1.0, 1.0)` | approximated | a closed solid's Beer-Lambert extinction (reached at `transmission_depth`, else at its instances' median mean chord), else blended into the base color (the tint at each surface crossed) |
| `transmission_depth` | `extras` | `0.0` | supported | the depth at which a solid's absorption reaches `transmission_color` |
| `transmission_scatter` | `extras` | `(0.0, 0.0, 0.0)` | missing | no volume scattering |
| `transmission_scatter_anisotropy` | `extras` | `0.0` | missing | no volume scattering |
| `transmission_dispersion_scale` | `extras` | `0.0` | missing | no dispersion |
| `transmission_dispersion_abbe_number` | `extras` | `20.0` | missing | no dispersion |
| `fuzz_weight` | `extras` | `0.0` | approximated | a Charlie sheen lobe (Neubelt visibility) over the coated base, albedo-scaled 1 - F E_fuzz (E from the cloth table, at most 1); image-based light from the prefiltered environment at the fuzz roughness |
| `fuzz_color` | `extras` | `(1.0, 1.0, 1.0)` | supported | the fuzz lobe's tint (constant or textured) |
| `fuzz_roughness` | `extras` | `0.5` | supported | the Charlie roughness alpha (glTF sheenRoughness^2) |
| `coat_weight` | `Material` | `0.0` | supported | the coat's coverage C: C f_coat + lerp(1, T (1 - E_coat), C) f_base |
| `coat_color` | `extras` | `(1.0, 1.0, 1.0)` | supported | the coat's transmittance T^(1 / mu_i + 1 / mu_o) (coat_color = T^2 at normal incidence) |
| `coat_roughness` | `Material` | `0.0` | supported | the coat's GGX roughness |
| `coat_roughness_anisotropy` | `extras` | `0.0` | missing | isotropic coat |
| `coat_ior` | `Material` | `1.6` | supported | the coat's own Schlick Fresnel F0((n - 1) / (n + 1))^2 and the base IOR ratio |
| `coat_darkening` | `extras` | `1.0` | supported | OpenPBR's lerp(1, (1 - K) / (1 - E_b K), C d) on the base under an OpenPBR coat |
| `thin_film_weight` | `extras` | `0.0` | missing | no thin-film iridescence |
| `thin_film_thickness` | `extras` | `0.5` | missing | no thin-film iridescence |
| `thin_film_ior` | `extras` | `1.4` | missing | no thin-film iridescence |
| `emission_luminance` | `Material` | `0.0` | supported | radiance [nits] |
| `emission_color` | `Material` | `(1.0, 1.0, 1.0)` | approximated | not attenuated by an OpenPBR coat (reported) |
| `geometry_opacity` | `Material` | `1.0` | supported | presence, with `ext.alpha_mode` BLEND |
| `geometry_thin_walled` | `Material` | `False` | supported | the core's surfaces are thin; a transmissive thin wall reflects its two interfaces' 2 F / (1 + F) (Schlick on that F0) |
| `geometry_normal` | `Slot.GEOMETRY_NORMAL` |  | supported | the normal map (`Slot.GEOMETRY_NORMAL`; strengths / flips: its scale / bias) |
| `geometry_coat_normal` | `extras.textures` |  | supported | the coat's own normal map (unbound: the unmapped normal; COAT_BASE_NORMAL: the base's) |
| `geometry_tangent` | `extras.textures` |  | missing | the mesh's UV tangent (per vertex) or the primitive's |
| `geometry_coat_tangent` | `extras.textures` |  | missing | isotropic coat: no tangent needed |
<!-- openpbr-inputs:end -->

</details>

### Textures and memory

Textures are the largest part of the memory of a big scene. By default raywarp halves images until they fit in 1024
pixels and compresses them on the GPU. To change that:

```python
gpu = rw.upload(host, options=rw.SceneOptions(textures=rw.TextureStorage(max_size=2048, compression="none")))
```

`compression` is `"auto"`, `"bc7"` (smaller still) or `"none"`. The scene functions take the same
`options=`.

### Changing textures and decals while running

A `DynamicTexture` replaces the image of a material from a Warp array or a torch tensor, on the
device: a screen, a gauge, a camera feed. A decal projects a picture or a colour onto whatever is
inside a box.

```python
import warp as wp

gpu = rw.upload(host)
bank = rw.DynamicTextureBank(gpu)
bank.add("screen", 32, 32, dtype="uint8", srgb=True, slot=0)  # slot: the texture it replaces
bank.update("screen", wp.zeros((32, 32, 4), dtype=wp.uint8, device=gpu.device))

r = rw.Renderer(gpu, nworld=1, cameras=[rw.CameraSpec()], resolution=(32, 24))
r.set_decals([rw.make_decal(pos=(0.0, 0.0, 0.0), size=(0.5, 0.5, 0.2), color=(0.9, 0.1, 0.1, 0.8))])
r.set_decals(None)  # none again
```

## What each format supports

**USD.** Meshes with two UV sets, primitives, instances and point instancers, cameras, UsdLux lights
and light linking. Materials: UsdPreviewSurface, MaterialX and MDL (OmniPBR, OmniGlass, OmniSurface
and others), with UDIM texture sets. Node graphs are baked into textures. Subdivision surfaces are drawn as their control
mesh, skinned meshes in their bind pose, and animation at one time (`rw.formats.usd.Options(time=...)`). Points, curves,
patches and volumes are not supported. Everything approximated or dropped is in the report.

Stages saved by Omniverse Kit use older light units. raywarp recognises them from the version stored
in the file. For a stage without one, pass
`rw.formats.usd.Options(lux_dialect=rw.formats.usd.Dialect.RTX_LEGACY)` as `adapter=`.

**glTF.** Metal-roughness and specular-glossiness materials, all their textures, vertex colours,
cameras, instancing, and the extensions for clear coat, transmission, volume, sheen, specular,
anisotropy, index of refraction, emissive strength, texture transforms and lights. Iridescence is
read but not rendered.

**MuJoCo.** Geoms, meshes, height fields, flexes, materials, textures, cameras and lights. If any light sets
`intensity`, all lights are physical; otherwise they follow MuJoCo's classic model. Not rendered: the
mirror `reflectance` of planes and boxes (use a low roughness instead), sites, tendons and skins.
`<numeric name="raywarp:alpha_cutoff:MATERIAL">` turns a material into a cut-out.

<details><summary>How each MuJoCo material field is read</summary>

<!-- mujoco-materials:begin (generated by tools/settings_table.py from raywarp.integrations.mujoco.materials; do not edit) -->
| MuJoCo | OpenPBR `rw.Material` |
| --- | --- |
| `mat_rgba rgb, a` | base_color, geometry_opacity (ext.alpha_mode BLEND when a < 1) |
| `mat_specular s` | specular_weight = 4 s^2 at specular_ior 1.5 (F0 = 0.16 s^2, exact): the device reflectance r is s. MuJoCo metals ignore s, and s = 0 keeps F90: ext.flags DIELECTRIC_SPECULAR_LEVEL preserves these native semantics |
| `mat_shininess` | specular_roughness = 1 - shininess, clipped, when roughness is unset (a batched live m.mat_shininess: per world, `shininess_inputs`) |
| `mat_roughness / metallic` | specular_roughness / base_metalness (-1, unset: `unset_*`, else 1 - shininess / 0, glTF) |
| `mat_emission e` | emission_luminance = e in MuJoCo's display-relative unit (`Capabilities.physical_emission` False); emission_color = rgb with the base texture (the core scales the textured base color), or the role="emissive" texture (white constant) |
| `mat_texid[role]` | rgb -> BASE_COLOR (wins over rgba); rgba -> BASE_COLOR + GEOMETRY_OPACITY (alpha); opacity -> GEOMETRY_OPACITY (red; with an rgba layer the device multiplies both: reported); orm -> OCCLUSION / SPECULAR_ROUGHNESS / BASE_METALNESS (red / green / blue; wins over the separate layers, read red); normal -> GEOMETRY_NORMAL (the plain unpack 2 t - 1, +Y up: the device's own decode of MuJoCo's top-left UVs); emissive -> EMISSION_COLOR |
| `mat_texrepeat` | each TextureRef's uv_xform scale |
| `mat_texuniform` | ext.flags UV_WORLD |
| `<numeric raywarp:alpha_cutoff:<mat>> c > 0 (an attached model's prefix P: P + the name names` | material P<mat>) ext.alpha_mode MASK, ext.alpha_cutoff c. The device tests the opacity layer's texel against c and draws what passes opaque: geometry_opacity 1, GEOMETRY_OPACITY from the opacity layer only (the rgba alpha is ignored; without an opacity layer the surface is opaque: both reported) |
<!-- mujoco-materials:end -->

</details>
