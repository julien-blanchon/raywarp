# Performance

## Measure first

`r.profile` renders some frames and says where the time and the memory go. Those frames run the
same code as normal ones.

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

Or from the shell: `raywarp profile scene.rayw --settings fast --worlds 64 --size 256x256`.

"Device" is time on the GPU. "Host" is the time Python takes to start the work.
What each effect costs is [below](#turn-off-what-you-do-not-need).

| stage | what it does |
| --- | --- |
| `prepare` | loads the programs the settings need |
| `scene`, `cameras`, `history` | reads the simulator, poses the cameras, prepares the temporal filter |
| `accel` | updates the structures that rays are traced against |
| `bakes` | indirect light and the light grid, when something changed |
| `trace` | the rays and the shading |
| `display` | temporal filter, exposure, tone mapping |
| `geometry` | exact depth and labels beside a temporally filtered image |
| `sensor`, `checks` | sensor effects; checks of the inputs |

If you time a loop yourself, call `wp.synchronize_device()` before you read the clock, and leave out the first
frames.

## Turn off what you do not need

`trace` is one number, but many effects share it. `features=True` measures each effect that your scene uses:
it turns one off, renders, and turns it on again.

```python
costs = r.profile(features=True).features
print(costs)
r.update_settings({"shadows.enabled": False})  # the setting of the row you choose
```

Or `raywarp profile scene.usd --features --worlds 64`. For every effect you get the setting that turns it off, the time
it saves, and how much the image changes: the share of pixels that look different, and the mean change of all of them.

- The savings overlap, so they do not add up. Turn one off, then measure again.
- The frame is timed twice, at the start and at the end. A saving smaller than the difference means nothing.
- Nothing else should run on the GPU meanwhile.
- Measure with the number of worlds and the image size that you train with: the shares depend on both.
- It renders with a second renderer beside yours, so your settings, images and temporal history stay as they are.
  This needs the memory of a second renderer; without enough it raises `MemoryError`.
- Automatic exposure measures every variant again, as if you had started with it. Turning off something that gives
  light therefore changes most pixels a little.

| effect | setting | what you lose |
| --- | --- | --- |
| `glass` | `transparency.enabled=False` | clear glass: you see through it as if it was not there. Beakers and windows disappear, also from depth and labels. Pale liquids disappear too; strongly coloured liquids and dark glass become solids of their colour. Surfaces with plain alpha blending become opaque. To keep the glass, try `glass layers` first |
| `glass layers` | `transparency.max_layers=1` | glass behind glass is only a tint, without its own light and reflections |
| `glass shadows` | `shadows.translucent="off"` | glass throws a full shadow, and a lamp behind it is dark |
| `reflections` | `reflections.enabled=False` | mirrors and polished floors show the sky and a plain blur of the surroundings, not the objects around them |
| `shadows` | `shadows.enabled=False` | all shadows: sun and lamps shine through walls, so rooms get much too bright |
| `shadow casters` | `shadows.max_casters=2` | weaker lamps no longer have shadows of their own |
| `shadow samples`, `shadow filter` | `shadows.samples=1`, `shadows.filter="off"` | soft edges |
| `exact lights` | `lighting.max_exact=4` | highlights and shadows of the weaker lamps. With few lamps it can be slower: check the measured saving |
| `area lights` | `lighting.area_lights="point"` | long highlights of tubes and panels; a surface close to a lamp gets a bright spot |
| `emissive lights` | `lighting.emissive_lights=False` | screens and glowing panels still glow, but light nothing directly: a hall lit by them gets dark |
| `contact occlusion` | `lighting.contact_ao=0.0` | the soft dark area where a moving object touches something ([what it costs](settings.md#what-contact-shadows-cost)) |
| `material layers` | `openpbr.layers=False` | brushed metal, cloth sheen, and the finer look of a clear coat |
| `texture anisotropy` | `surfaces.anisotropy=1` | sharp textures on floors seen at a low angle |
| `temporal filter` | `aa.mode="none"` | smooth edges |
| `full resolution` | `aa.scale=0.67` | some sharpness, mostly in motion ([more](settings.md#what-each-group-does)) |
| `indirect light` | `gi.enabled=False` | light that bounces. Indoors this can make the image much brighter, not only darker: with an environment map the sky's light then comes through the walls, without one the shadows turn black. Best left on indoors |
| `bloom` | `post.bloom_strength=0.0` | the glow around bright spots |

`rw.FAST` turns most of these off at once.

## Other ways to make it faster

| if this is large | try |
| --- | --- |
| everything | a smaller image, or fewer cameras |
| `bakes` in every frame | `gi.relight="on_request"`; `gi.enabled=False` outdoors |
| `accel` | fewer objects under `PerWorld(pose=...)`: each has a copy in every world |
| host time above device time | [capture](robotics.md#physics-and-rendering-in-one-graph) the step and the render |
| finished worlds | `render(d, active=ids)` ([robotics](robotics.md#episode-resets-and-finished-worlds)) |

- One renderer with many worlds is faster than many renderers with few.
- If the policy uses only depth or labels, do not request colour.
- `.numpy()` in the loop makes the GPU wait. Use `.torch()`.
- For several GPUs, run one process per GPU.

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
| Franka arm on a plain floor, poses read every frame (`franka`) | 0.58 ms | 8,740 | 100,000 | 1.15 ms | 0.88 ms |
| Apartment (`polyhaven_apartment`) | 0.34 ms | 4,640 | 53,900 | 1.67 ms | 0.92 ms |
| Sponza courtyard (`sponza`) | 0.72 ms | 2,640 | | | |
| Loading yard, outdoors (`loading_yard`) | 0.96 ms | 2,170 | | | |
| Classroom (`blender_classroom`) | 1.10 ms | 1,490 | 20,600 | 5.20 ms | 2.81 ms |
| Kitchen (`morning_kitchen`) | 1.81 ms | 1,140 | | | |
| Laboratory with glassware (`titration_bench`) | 1.83 ms | 1,060 | | | |
| Atelier (`atelier`) | 2.32 ms | 992 | 12,600 | 7.71 ms | 4.51 ms |
| Warehouse, 230 lamps (`mega_warehouse`) | 1.93 ms | 774 | 10,100 | 9.64 ms | 4.88 ms |

The other sizes are listed for five of the scenes. With 4,096 worlds at 128 x 128 the images per second stay
within 1 % of those with 512, and `franka` makes 10 % more.

How it was measured:

- Every world has one camera, each at a slightly different place. The images stay on the GPU.
- The time is the median of three intervals of about 0.4 s, each ended by waiting for the GPU.
- No physics runs, and the indirect light was baked before.
- Only `franka` moves: its robot follows the simulator's state, as in a training loop. That costs about 0.4 ms with
  1 world and 1.8 ms with 64 at 512 x 512. Loaded from USD and standing still, it takes 0.15 ms and 5.57 ms.
- With more than one world, the yard, the kitchen, the laboratory and the warehouse use smaller textures.
- The version is 0.4.1 before its release.

```bash
python -m benchmarks matrix --scene atelier franka
```

[`benchmarks/`](../benchmarks/README.md) describes the scenes and the tool, so you can measure your own GPU.

## The CPU

Everything runs on the CPU with the same images up to rounding. Use it for tests and for debugging:
create the scene under `wp.ScopedDevice("cpu")`. Rendering uses every core.
