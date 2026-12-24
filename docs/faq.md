# Troubleshooting

Two prints answer most questions:

- `print(scene.report)`: what a loaded file contained, and what could not be read.
- `print(r.explain())`: which effects are active, and which setting turned each one on or off.

Then find the symptom: [too dark or too bright](#too-dark-or-too-bright), [image quality](#image-quality),
[missing objects and wrong colours](#missing-objects-and-wrong-colours),
[changes that do not show](#changes-that-do-not-show), [errors and speed](#errors-and-speed).

## Too dark or too bright

raywarp warns when the first image of a camera is black or largely white.

| symptom | what to do |
| --- | --- |
| the image is black | Usually the scene has no lights. Newton models never have any, and many USD files have none: pass `lighting=rw.Lighting.studio()` ([lights](scenes.md#light-a-scene)). Else the camera may be inside an object. |
| the first MuJoCo image is black or shows the wrong view | Call `mjw.forward(m, d)` before the first render: it puts the cameras and lights in their places. |
| a room is dark | Leave `gi.enabled` on, so that light bounces. Add a light, or a constant fill with `lighting.fill=0.05`. |
| metals are black | A metal shows its surroundings. Give the scene an environment map. |
| the image was fine and gets too dark or too bright | Exposure is measured on the first frame and then kept. For a camera that travels or light that changes, use `exposure.adaptation="continuous"`. |
| every image is too dark or too bright | Set `exposure.compensation`: 1 is twice as bright. With `exposure.mode="manual"`, lower `exposure.ev100` for a brighter image. |
| sunlit parts are fine, shadows are black | The sun and the sky are probably in different units ([units](scenes.md#units-and-exposure)). |

## Image quality

| symptom | what to do |
| --- | --- |
| moving things leave a faint trail | The default blends each frame with the previous ones. Set `aa.mode="none"`, with `aa.spp=2` for smooth edges. |
| a reset world shows a trace of the last episode | Call `r.reset_worlds(ids)` when an episode restarts. |
| shadows of large lights look grainy | Set `shadows.filter="penumbra"` with 1 or 2 `shadows.samples`, or leave the filter off and raise `shadows.samples`. |
| CPU and GPU images differ slightly | Expected: rounding differs, and a pixel on an edge can fall on either side. |

## Missing objects and wrong colours

| symptom | what to do |
| --- | --- |
| a texture or material is missing or wrong | Read `scene.report`. Usually a file is not where the scene says, or raywarp does not support the shader. |
| glass is gone | With `transparency.enabled=False` clear glass is not drawn at all ([what else changes](performance.md#turn-off-what-you-do-not-need)). A label printed on it is an object of its own, so it stays and floats. |
| a MuJoCo scene shows red or green blocks over its meshes | Its collision shapes are in geom group 0, which MuJoCo and raywarp draw by default. Choose the groups to draw: `rw.integrations.mujoco.scene(mjm, m, adapter=rw.integrations.mujoco.Options(geom_groups=(1, 2)))`. |
| Newton colours look darker than MuJoCo's | Newton defines `shape_color` as sRGB, but its MJCF importer stores MuJoCo's linear colour unchanged. raywarp follows Newton. |
| an object disappears far away | An object that moves is not drawn when it is more than about 1 km from the rest of its world. |
| in a large batch, stickers, markers or edges break up in some worlds (OptiX) | An object of that world is far away, often because it fell. That makes the positions of the whole batch less exact, and surfaces that nearly touch mix. Reset the world, or hide the object with `visible`. The software tracer does not have this limit. |

## Changes that do not show

| symptom | what to do |
| --- | --- |
| a changed setting | `RenderSettings` cannot be changed in place. Use `r.update_settings(...)`. |
| a changed MuJoCo colour | A field declared in `rw.PerWorld` wins over the model's array. |
| a changed MuJoCo light intensity, metalness or texture image | raywarp reads these once, from the host model. Make the scene again, or declare the field in `rw.PerWorld`. |
| a mesh or texture file that you edited and loaded again at once | MuJoCo keeps files in a cache and compares them by whole seconds. Call `mujoco.mj_clearCache(mujoco.mj_getCache())` before you load the model. |
| a wall or shelf that you moved | raywarp stores fixed objects once for all worlds. Declare the ones that move with `rw.PerWorld(pose=[...])` ([randomisation](domain_randomisation.md#what-can-vary)). |

## Errors and speed

| symptom | what to do |
| --- | --- |
| the first frame is slow | Run `raywarp warmup` once. In a container, keep both [cache folders](install.md#where-files-are-stored) on a mounted volume. With `performance.scene_compile=True` each new scene compiles for some seconds, by design. |
| loading a USD scene from a network drive is slow | Copy it to a local disk, or convert it once with `raywarp prepare`. |
| rendering is slow | `raywarp profile SCENE --features` shows what each effect costs and which setting turns it off ([performance](performance.md#turn-off-what-you-do-not-need)). |
| `StaleBinding` | A captured graph no longer matches the arrays or the settings. Capture it again ([when](robotics.md#physics-and-rendering-in-one-graph)). |
| OptiX is not available | `raywarp info` says why. Usually the driver is older than R580, or a container lacks the graphics capability (`NVIDIA_DRIVER_CAPABILITIES=all`). The software tracer works without OptiX ([how to switch](install.md#which-gpu-runs-what)). |
| out of memory | See [using less memory](performance.md#use-less-memory). |
