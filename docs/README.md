# Documentation

New here? [Install raywarp](install.md), then render your first scene with the [quickstart](quickstart.md).

| you want to | read |
| --- | --- |
| load a USD, glTF or MJCF file, build a scene in Python, add lights, set materials | [Scenes and formats](scenes.md) |
| render a simulation, train on the images, connect mjlab, Isaac Lab, torch or JAX | [Robotics](robotics.md) |
| give every world its own colours, lights, textures or objects | [Randomisation](domain_randomisation.md) |
| set up cameras; get depth, labels, boxes, point clouds, LiDAR, sensor noise | [Cameras, outputs and sensors](cameras.md) |
| choose a preset or change one effect | [Settings and presets](settings.md) |
| record a video or save a dataset | [Video and datasets](recording.md) |
| find out why an image looks wrong or an error stops you | [Troubleshooting](faq.md) |
| make it faster or use less memory | [Performance](performance.md) |
| see examples with their scripts | [Gallery](gallery.md), and the short scripts in [`examples/`](../examples/README.md) |
| edit a scene file and see it again within about a second | [raywarp-live](../live/README.md), a separate tool |
| understand what happens in a frame | [How it works](how-it-works.md) |
| change raywarp itself | [CONTRIBUTING.md](../CONTRIBUTING.md) |

## Words used on every page

| word | meaning |
| --- | --- |
| world | one copy of the simulation, also called an environment. raywarp renders all of them in one call. |
| scene | what raywarp draws: objects, materials, lights and cameras |
| device | the GPU, or the CPU if you chose it; "host" is the Python side with its own memory |
| output | an image the renderer writes: colour, depth, labels and so on |
| tracer | the part that finds what a ray hits: OptiX, or raywarp's own software tracer |
| indirect light | light that reaches a surface after bouncing off others |
| bake | to compute indirect light once and store it |
| temporal filter (TAA) | blends each frame with the earlier ones, for smooth edges |
