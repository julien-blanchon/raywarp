# Performance

## Quick wins

Start with these. Only the first two change the image.

| do this | because |
| --- | --- |
| use the preset [`rw.FAST`](settings.md#presets) | it turns off most of the costly effects |
| render smaller images, with fewer cameras | every pixel costs time |
| request only the [outputs](cameras.md#outputs) you use | a policy that uses only depth or labels needs no colour, and then nothing is shaded |
| put all worlds in one renderer | many renderers with few worlds each are slower |
| read images with `.torch()` | `.numpy()` in the loop makes the GPU wait |
| skip finished worlds: `render(d, active=ids)` | only the listed worlds are drawn ([robotics](robotics.md#episode-resets-and-finished-worlds)) |
| [compile for your scene](#compile-for-one-scene) | worth it for long runs on one scene |
| run one process per GPU | each renderer uses one GPU |

## See where the time goes

`r.profile` renders some frames, with the same code as normal ones, and prints the time of each stage and the memory of
each part.

```python
import numpy as np

import raywarp as rw

b = rw.SceneBuilder()
b.add_instance("box", size=(4.0, 4.0, 0.1), xform=np.c_[np.eye(3), [0.0, 0.0, -0.1]])
b.add_instance("box", size=(0.4, 0.4, 0.4), xform=np.c_[np.eye(3), [0.0, 0.0, 0.4]])
b.add_light(rw.Light.point((1.5, -1.5, 3.0), intensity=80.0))
b.add_camera("cam", rw.scene.Camera(xform=np.c_[np.eye(3), [0.0, 0.0, 3.0]]))
r = rw.Renderer(rw.upload(b.build()), nworld=2, cameras=None, resolution=(16, 16))
profile = r.profile(warmup=1, repeats=3)
print(profile)
print(profile.stages["trace"].device, profile.memory["textures"])  # ms per frame, bytes
```

From the shell: `raywarp profile scene.rayw --settings fast --worlds 64 --size 256x256`.

"Device" is time on the GPU. "Host" is the time Python takes to start the work. If the host time is the larger one,
[capture](robotics.md#physics-and-rendering-in-one-graph) the step and the render in one graph.

| stage | what it does | if it is large |
| --- | --- | --- |
| `prepare` | loads the programs the settings need | |
| `scene`, `cameras`, `history` | reads the simulator, poses the cameras, prepares the temporal filter | |
| `accel` | updates the structures that rays are traced against | leave what never moves out of `PerWorld(pose=...)` ([what moving objects cost](#what-moving-objects-cost)) |
| `bakes` | indirect light and the light grid, when something changed | if it runs in every frame: `gi.relight="on_request"`, or `gi.enabled=False` outdoors |
| `trace` | the rays and the shading | [turn off](#turn-off-what-you-do-not-need) what you do not need |
| `display` | temporal filter, exposure, tone mapping | |
| `geometry` | exact depth and labels beside a temporally filtered image | |
| `sensor`, `checks` | sensor effects; checks of the inputs | |

To time a loop yourself, call `wp.synchronize_device()` before you read the clock, and leave out the first frames.

## Turn off what you do not need

`features=True` measures each effect that your scene uses: it turns one off, renders, and turns it on again.

```python
costs = r.profile(features=True).features
print(costs)
r.update_settings({"shadows.enabled": False})  # the setting of the row you choose
```

From the shell: `raywarp profile scene.usd --features --worlds 64`. For every effect you get the setting that turns it
off, the time it saves, the share of pixels that look different, and the mean change of all pixels.

- Measure with the number of worlds and the image size that you train with, and with nothing else on the GPU.
- The savings overlap, so they do not add up. Turn one off, then measure again.
- The frame is timed twice, at the start and at the end. A saving smaller than the difference means nothing.
- With automatic exposure, turning off something that gives light changes most pixels a little.
- Your renderer stays as it is. The measurement uses a second one, and raises `MemoryError` if the GPU has no room for it.

| effect | setting | what you lose |
| --- | --- | --- |
| `glass` | `transparency.enabled=False` | clear glass: you see through it as if it was not there. Beakers and windows disappear, also from depth and labels. Pale liquids disappear too; strongly coloured liquids and dark glass become solids of their colour. Surfaces with plain alpha blending become opaque. To keep the glass, try `glass layers` first |
| `glass layers` | `transparency.max_layers=1` | glass behind glass is only a tint, without its own light and reflections |
| `glass shadows` | `shadows.translucent="off"` | glass throws a full shadow, and a light behind it is dark |
| `reflections` | `reflections.enabled=False` | mirrors and polished floors show the sky and a plain blur of the surroundings, not the objects around them |
| `shadows` | `shadows.enabled=False` | all shadows: sun and lights shine through walls, so rooms get much too bright |
| `shadow casters` | `shadows.max_casters=2` | weaker lights no longer have shadows of their own |
| `shadow samples`, `shadow filter` | `shadows.samples=1`, `shadows.filter="off"` | soft edges |
| `exact lights` | `lighting.max_exact=4` | highlights and shadows of the weaker lights. With few lights it can be slower: check the measured saving |
| `area lights` | `lighting.area_lights="point"` | long highlights of tubes and panels; a surface close to a light gets a bright spot |
| `emissive lights` | `lighting.emissive_lights=False` | screens and glowing panels still glow, but light nothing directly: a hall lit by them gets dark |
| `contact occlusion` | `lighting.contact_ao=0.0` | the soft dark area where a moving object touches something ([what it costs](#what-contact-shadows-cost)) |
| `material layers` | `openpbr.layers=False` | brushed metal, cloth sheen, and the finer look of a clear coat |
| `texture anisotropy` | `surfaces.anisotropy=1` | sharp textures on floors seen at a low angle |
| `temporal filter` | `aa.mode="none"` | smooth edges |
| `full resolution` | `aa.scale=0.67` | some sharpness, mostly in motion ([more](settings.md#smooth-edges-aa)) |
| `indirect light` | `gi.enabled=False` | light that bounces. Indoors this can make the image much brighter, not only darker: with an environment map the sky's light then comes through the walls, without one the shadows turn black. Best left on indoors |
| `bloom` | `post.bloom_strength=0.0` | the glow around bright spots |

### What moving objects cost

Declare every object that a robot could touch, not only the ones that you expect to move. A robot at a table with 300
objects, among them glasses, cans and balls, takes almost the same time whether they can move or not:

| 64 worlds, 512 x 512 | only the robot moves | all 300 objects can move |
| --- | ---: | ---: |
| `FAST` | 12.2 ms | 12.5 ms |
| `BALANCED` | 15.8 ms | 17.0 ms |
| `QUALITY` | 36.0 ms | 36.9 ms |

In a scene where nothing moves yet, the first object costs the most, because each ray then also looks for the world's own
objects. With a robot you pay that anyway. Hundreds more add little:

| `BALANCED`, 64 worlds, 512 x 512 | all fixed | 10 can move | every small object can move |
| --- | ---: | ---: | ---: |
| Apartment | 12.2 ms | 13.5 ms | 14.0 ms (98 objects) |
| Loading yard, outdoors | 21.6 ms | 23.4 ms | 24.7 ms (691) |
| Classroom | 27.5 ms | 29.8 ms | 31.5 ms (637) |
| Atelier | 31.8 ms | 34.7 ms | 37.6 ms (845) |
| Laboratory with glassware | 37.6 ms | 41.9 ms | 44.8 ms (748) |
| Kitchen | 44.6 ms | 48.6 ms | 52.1 ms (2,060) |
| Warehouse, 230 lamps | 54.4 ms | 57.7 ms | 64.1 ms (2,872) |

A lamp that can move costs more than another object, because its light then differs between worlds. Walls and floors
should stay fixed: only fixed objects give indirect light.

### What contact shadows cost

About 0.05 ms per frame, plus a part that grows with the pixels near moving objects and the number of objects that overlap
there. Without moving objects they cost nothing.

<details><summary>Measured with the default settings on an RTX PRO 6000, at commit 045a181fd</summary>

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

</details>

## Compile for one scene

raywarp's ready-made programs start at once with any scene, but they carry a little code your scene may not need.
For a training run of hours, let the driver compile the programs for your scene alone:

```python
settings = rw.RenderSettings().replace({"performance.scene_compile": True})  # give it to rw.Renderer
```

The image is the same. The first image of a new scene waits 4 to 17 seconds; the driver keeps the result on disk, so the
next run does not wait. A feature that turns on or off, or a table that changes size, compiles again: leave it off while
you edit a scene. It needs OptiX; the software tracer raises.

| 64 worlds, 512 x 512 | ready-made | compiled for the scene |
| --- | ---: | ---: |
| Franka arm on a plain floor (`franka`) | 5.84 ms | 5.01 ms |
| Unitree G1 (`unitree_g1`) | 5.06 ms | 4.57 ms |
| Apartment (`polyhaven_apartment`) | 12.6 ms | 10.7 ms |
| Classroom (`blender_classroom`) | 27.5 ms | 25.2 ms |
| Atelier (`atelier`) | 33.4 ms | 29.8 ms |
| Kitchen (`morning_kitchen`) | 40.2 ms | 35.7 ms |
| Laboratory with glassware (`titration_bench`) | 40.3 ms | 34.3 ms |
| Warehouse, 230 lamps (`mega_warehouse`) | 55.1 ms | 49.2 ms |

These scenes make 9 to 18 % more images per second. The ready-made programs lose time in two ways: they check for kinds of
light and material that your scene does not have, and they read values that the driver can only build in for one scene.
Glass repeats this at each surface that a ray crosses.

## Use less memory

- Request fewer outputs, with `dtype="float16"`. Memory grows with worlds x cameras x pixels.
- Lower the texture size: `rw.SceneOptions(textures=rw.TextureStorage(max_size=512))`
  ([textures](scenes.md#textures-and-memory)).
- Use fewer probes for the indirect light: `gi.max_probes`.
- `aa.mode="none"` keeps no earlier frame.

`print(profile)` lists the memory by owner.

## Benchmarks

`BALANCED` on one RTX PRO 6000 (Blackwell) with OptiX, colour output only:

| scene | 1 world, 512 x 512 | 64 worlds, 512 x 512: images/s | 512 worlds, 128 x 128: images/s | 1 world, 1920 x 1080 | the same, `aa.scale` 2/3 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Franka arm on a plain floor, poses read every frame (`franka`) | 0.54 ms | 11,000 | 149,000 | 1.11 ms | 0.84 ms |
| Unitree G1, poses read every frame (`unitree_g1`) | 0.38 ms | 12,700 | 169,000 | 0.87 ms | 0.65 ms |
| Apartment (`polyhaven_apartment`) | 0.34 ms | 5,150 | 75,100 | 1.62 ms | 0.90 ms |
| Sponza courtyard (`sponza`) | 0.83 ms | 3,270 | 43,700 | 2.58 ms | 1.56 ms |
| Loading yard, outdoors (`loading_yard`) | 0.82 ms | 2,990 | 39,000 | 3.08 ms | 1.81 ms |
| Classroom (`blender_classroom`) | 0.88 ms | 2,320 | 32,800 | 3.54 ms | 2.03 ms |
| Atelier (`atelier`) | 1.53 ms | 1,920 | 25,600 | 4.32 ms | 2.71 ms |
| Kitchen (`morning_kitchen`) | 1.55 ms | 1,590 | 20,500 | 5.33 ms | 3.10 ms |
| Laboratory with glassware (`titration_bench`) | 1.61 ms | 1,580 | 20,800 | 4.73 ms | 2.87 ms |
| Warehouse, 230 lamps (`mega_warehouse`) | 1.67 ms | 1,160 | 14,500 | 6.31 ms | 3.46 ms |

With 4,096 worlds at 128 x 128 the images per second stay within 1 % of those with 512; the two robots make 12 to
16 % more.

<details><summary>How it was measured</summary>

- Every world has one camera, each at a slightly different place. The images stay on the GPU.
- The time is the median of three intervals of about 0.4 s, each ended by waiting for the GPU.
- No physics runs, and the indirect light was baked before.
- Only `franka` and `unitree_g1` can move: their robot follows the simulator's state, as in a training loop.
- With more than one world, the yard, the kitchen, the laboratory and the warehouse use smaller textures.
- The version is 0.4.1 before its release.

</details>

```bash
python -m benchmarks matrix --scene atelier franka
```

[`benchmarks/`](../benchmarks/README.md) describes the scenes and the tool, so you can measure your own GPU.

## The CPU

Everything runs on the CPU with the same images up to rounding. Use it for tests and for debugging:
create the scene under `wp.ScopedDevice("cpu")`. Rendering uses every core.
