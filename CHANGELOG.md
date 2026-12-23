# Changelog

## 0.4.1 (unreleased)

### Added

- `raywarp profile` and `Renderer.profile`: the time of each step and the memory by owner.
- One benchmark tool, `python -m benchmarks`, with raywarp, MuJoCo Warp, Newton, Madrona and ManiSkill.
- Cameras of different sizes work with TAA and with the `motion` output.
- UDIM texture sets are read on MDL and MaterialX inputs too.

### Changed

- `raywarp warmup` compiles raywarp's programs once, for every scene ([setup](docs/install.md#the-one-time-setup)). On
  OptiX, the first frame of a new combination of scene and settings can still take about 3 to 12 seconds.
- Indirect light is computed faster.
- Indirect light keeps its energy: rooms lit by a window get brighter, up to twice as bright. `gi.rays` is 1024, was 256.
- In a plain room, indirect light was 5 to 12 % too bright. It is now within 2 % of an exact path tracer.
- The mjlab adapter works with the published mjlab (1.6.2). `RaywarpCameraSensorCfg` is a camera sensor with its own
  renderer, and its options `raywarp_settings`, `raywarp_per_world` and `raywarp_lighting` are now `settings`,
  `per_world` and `lighting`.
- `raywarp[mujoco]` installs MuJoCo and MuJoCo Warp from 3.11 to 4.0. MuJoCo Warp 4.1 renamed arrays that raywarp reads.
- The Isaac Lab adapter is tested with 3.1.0. Version 3.0 is no longer tested.
- `aa.scale` upscales with the temporal filter itself, down to 2/3 of the size. A lower value raises. Depth and labels
  keep the full resolution.
- Scenes with more than 128 lights use the light grid too: a lamp behind a wall or a rack no longer shines through.
  The light tree and its setting `lighting.light_bvh` are gone.
- `FAST` lights three see-through surfaces along a ray, was two: a coloured pane behind another one no longer disappears.
- The software tracer draws every frame with the same pixel programs as OptiX.
- Editing a kernel compiles only the programs whose code changed.
- The caches keep themselves under 20 GB. Compiled programs are never deleted.
- The documentation is rewritten: fewer pages, and every example runs in the tests.

### Fixed

- A light with intensity 0 in the scene file can be turned on per world with `light.strength` alone,
  and a sky with intensity 0 with `env.intensity`.
- A scene could show the stored indirect light of the same scene with other parts drawn, such as MuJoCo collision geoms.
  Stored bakes of older versions are no longer read.
- Bumpy surfaces no longer sparkle in the distance.
- Worlds with their own `specular_ior`, `coat_weight` or `alpha_cutoff` get the same indirect light in a batch as alone.
- The indirect light of a world no longer depends on the other worlds, or on what was drawn first
  ([details](docs/domain_randomisation.md#indirect-light)).
- With TAA, a moving shadow or a switched light no longer leaves outlines behind.
- With several worlds, `shadows.filter="penumbra"` could read the shadows of another world.
- Isaac Lab's `randomize_visual_material` events reach the image instead of raising.
- A per-world material field on a scene without materials raises.
- `lighting.max_exact` and `reflections.max_exact` above 8 raise. They made some scenes up to 3 times too bright, and
  changed nothing in others. `None` still shades every light in full.
- A room with a sun outside keeps the shadows and highlights of its lamps.
- Glowing bulbs and spheres light the scene. A panel hidden behind another mesh no longer counts as a light.
- Sky images follow `TextureStorage.max_size`.
- USD scenes with many large images, and scenes on network drives, load faster.
- `rw.Lighting` warns when physical and display-relative lights are mixed.
- `render()` returns only the outputs you asked for. `depth` and `motion` could be internal images of TAA, and
  `point_cloud()` and `nocs()` were wrong with them. They raise without the `depth` output.
- `rw.Lighting` raises for an 8-bit `envmap` array (it was 255 times too bright), for one that is not twice as wide as
  high, and for `envmap_intensity` or `envmap_rotation` without one.
- `shadows.filter="penumbra"` raises with more than 2 `shadows.samples` or with `aa.spp=2`, where it did nothing.
- `shadows.filter="penumbra"` softens the shadows of every traced light. With more lights than `shadows.max_casters` they were
  hard, and with `shadows.samples=1` only the strongest light's shadow was soft.
- `shadows.max_casters` above 8 raises: 9 to 16 traced 8 lights. `None` traces every light.
- `explain()` lists every image effect, and the settings that nothing uses.
- With more than 1,024 moving shapes, contact AO gave another image each time for the same seed. It is the same now, and it
  uses all of its 1,024 shapes.

### Removed

| removed | use instead |
| --- | --- |
| the analytic and the neural upscaler (`aa.tsr`) | `aa.scale` |
| the `mjlab.rgb_renderers` entry point, `MjlabRgbRenderer`, `raywarp_usd_stage`, `raywarp_scene_options` | a plain `Renderer` beside mjlab ([robotics](docs/robotics.md#mjlab)) |
| `Renderer.reset_history` | `Renderer.reset_worlds` |
| `shadows.area_rays`, `shadows.temporal_compaction` | `shadows.samples` |
| `gi.basis` | nothing to set: light changes are recombined without rays |
| textures on lights (`Light.texture`) | an emissive material |
| different glass per world | place both objects and switch with `PerWorld(visible=...)` |
| the denoiser (`post.denoiser`, `post.svgf_*`) and `reflections.mode` | the temporal filter |
| `post.dof_mode`, `post.dof_max_coc` | `post.dof_aperture` |
| subsurface scattering (`post.sss_*`, `subsurface_*`) | none: loaders use a plain colour and report it |
| radar and ultrasonic sensors | none |
| mesh merging and simplification (`merge_static_meshes`, `mesh_lod`), the `meshopt` extra | simplify meshes before loading |
| the empty extras `raywarp[gltf]` and `raywarp[viewer]` | plain `raywarp` |
| BC1 textures | `compression="auto"` or `"bc7"` |
| `CpuMujocoRenderer`, `feed_mjdata`, `patch_robosuite`, `patch_dm_control` | `examples/mujoco_cpu.py` |

## 0.4.0

The project was renamed from warp-pbr to raywarp. There are no aliases for the old names.

| before | now |
| --- | --- |
| `pip install warp-pbr`, `import warp_pbr as wpr` | `pip install raywarp`, `import raywarp as rw` |
| `WARP_PBR_*`, `~/.cache/warp_pbr` | `RAYWARP_*`, `~/.cache/raywarp` |
| `.wpbr` files | `.rayw` files; convert the scenes again |
| `raywarp.mujoco`, `.newton`, `.isaaclab` | `raywarp.integrations.*` |
| `raywarp.usd`, `raywarp.gltf` | `raywarp.formats.*` |
| `warp-pbr-viewer` | `raywarp view` |
| `rw.presets.*` | the dicts `rw.FAST`, `rw.BALANCED`, `rw.QUALITY` |
| `LightSpec`, `SceneLighting`, `HeadlightSpec` | `rw.Light`, `rw.Lighting`, `rw.Headlight` |
| `metallic`, `roughness`, `ior`, `transmission`, `opacity`, `clearcoat` | the OpenPBR names: `base_metalness`, `specular_roughness`, `specular_ior`, `transmission_weight`, `geometry_opacity`, `coat_weight` |
| `Renderer.set_world_skip(mask)` | `render(sim, active=ids)` |
| `lighting.contact_ao_radius` | none: not needed |

Material defaults are now those of OpenPBR: base colour 0.8 and roughness 0.3, where both used to be 1.

New: OpenPBR materials, direct glTF and MaterialX readers, more output images, bounding boxes, LiDAR,
sensor effects, colour tables, decals, textures that change while running, the JAX bridge, the Isaac Lab renderer, and video recording.

## 0.3.0 (2026-10-28)

Settings became grouped dataclasses. The host scene, the core and the adapters became separate packages. Requires Warp 1.18 and
Python 3.12.

The full notes of 0.3.0 and 0.4.0 are in the
[history of this file](https://github.com/julien-blanchon/raywarp/blob/v0.4.0/CHANGELOG.md).
