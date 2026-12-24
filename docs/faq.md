# Troubleshooting

`print(r.explain())` shows which effects are active and which setting turned each one on or off.
`print(scene.report)` lists what a loaded file contained and what could not be read.

## Too dark or too bright

raywarp checks the first image of each camera and warns when it is black or largely clipped.

| symptom | what to do |
| --- | --- |
| the image is black | The scene probably has no lights. Newton models never have any, and many USD files have none: pass `lighting=rw.Lighting.studio()` ([lights](scenes.md#light-a-scene)). Also check that the camera is not inside an object. For MuJoCo, call `mjw.forward(m, d)` before the first render. |
| a room is dark | Leave `gi.enabled` on, so that light bounces. Add a lamp, or a constant fill with `lighting.fill=0.05`. |
| metals are black | A metal shows its surroundings. Give the scene an environment map. |
| everything is too dark or too bright | Exposure is automatic, measured on the first frame and then kept. For a camera that travels, use `exposure.adaptation="continuous"`. With `exposure.mode="manual"`, a lower `exposure.ev100` is brighter. |
| sunlit parts are fine, shadows are black | The sun and the sky are probably in different units ([units](scenes.md#units-and-exposure)). |

## Image quality

| symptom | what to do |
| --- | --- |
| moving things leave a faint trail | The default blends each frame with the previous ones. Set `aa.mode="none"`, with `aa.spp=2` for smooth edges. |
| a reset world shows a trace of the last episode | Call `r.reset_worlds(ids)` when an episode restarts. |
| shadows of large lights look grainy | Set `shadows.filter="penumbra"` with 1 or 2 `shadows.samples`, or leave the filter off and raise `shadows.samples`. |
| a texture or material is missing or wrong | Read `scene.report`. The usual causes are a file that is not where the scene says, or a shader that raywarp does not support. |
| a MuJoCo scene shows red or green blocks over its meshes | Its collision shapes are in geom group 0, which MuJoCo and raywarp draw by default. Choose the groups to draw: `rw.integrations.mujoco.scene(mjm, m, adapter=rw.integrations.mujoco.Options(geom_groups=(1, 2)))`. |
| Newton colours look darker than MuJoCo's | Newton defines `shape_color` as sRGB, but its MJCF importer stores MuJoCo's linear colour unchanged. raywarp follows Newton. |
| in a large batch, stickers, markers or edges break up in some worlds (OptiX) | An object of that world is far away, often because it fell. It makes the positions of the whole batch less exact, by up to 0.7 mm with 1,000 worlds and an object 100 m away. Surfaces closer together than that mix. Reset the world, or hide the object with `visible`. Objects more than 1 km away are not drawn and do no harm. `performance.traversal="software"` does not have this limit. |
| CPU and GPU images differ slightly | Expected: rounding differs, and a pixel on an edge can fall on either side. |

## Changes that do not show

| symptom | what to do |
| --- | --- |
| a changed setting | `RenderSettings` cannot be changed in place. Use `r.update_settings(...)`. |
| a changed MuJoCo colour | A field declared in `rw.PerWorld` wins over the model's array. |
| a changed MuJoCo light intensity, metalness or texture | MuJoCo Warp does not hold these, so they are read once. Make the scene again, or declare the field in `rw.PerWorld`. |
| a wall or lamp that you moved | Scenery is treated as fixed and its indirect light is baked. Declare what moves ([randomisation](domain_randomisation.md)). |

## Glass is gone

With `transparency.enabled=False` clear glass is not drawn at all ([what else
changes](performance.md#turn-off-what-you-do-not-need)). A label printed on a glass is an object of its own, so it stays
and floats.

## Errors and speed

| symptom | what to do |
| --- | --- |
| the first frame is slow | Run `raywarp warmup` once. With OptiX, a new combination of scene and settings still compiles on its first image ([setup](install.md#the-one-time-setup)). Make sure `RAYWARP_CACHE_DIR` is not empty and that the cache folders survive container restarts. |
| loading a USD scene from a network drive is slow | Copy it to a local disk, or convert it once with `raywarp prepare`. |
| a scene with many lamps or much glass is slow | `raywarp profile SCENE --features` shows what each effect costs and which setting turns it off. All of them are listed in [turn off what you do not need](performance.md#turn-off-what-you-do-not-need). |
| `StaleBinding` | A captured graph no longer matches the arrays or the settings. Capture it again. |
| OptiX is not available | `raywarp info` says why. Usually the driver is older than R580, or a container lacks the graphics capability (`NVIDIA_DRIVER_CAPABILITIES=all`). `performance.traversal="software"` works without OptiX. |
| out of memory | See [using less memory](performance.md#use-less-memory). |
