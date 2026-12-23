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

"Device" is time on the GPU. "Host" is the time Python takes to start the work. To see what an effect costs,
turn it off with `r.update_settings` and profile again.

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

## Make it faster

| if this is large | try |
| --- | --- |
| everything | a smaller image, or fewer cameras |
| `trace` | `rw.FAST`; `reflections.enabled=False`; `shadows.samples=1`; fewer `shadows.max_casters` |
| `trace` at high resolution | `aa.scale=0.67` with the temporal filter |
| `display` | `aa.mode="none"`, `lighting.contact_ao=0` |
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
- Lower the texture size: `rw.SceneOptions(textures=TextureStorage(max_size=512))`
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

How it was measured: every world has one camera, each at a slightly different place. The time is the median of
three intervals of about 0.4 s, each ended by waiting for the GPU. The images stay on the GPU. No physics runs,
and the indirect light was baked before. `franka` reads its robot's poses from the simulator's state in every
frame, as a training loop does, and rebuilds each world's structure. That costs about 0.4 ms with 1 world and
1.8 ms with 64 at 512 x 512: the same scene loaded from USD, standing still, takes 0.15 ms and 5.57 ms. The
other scenes stand still. For more than one world, the yard, the kitchen, the laboratory and the warehouse use
smaller textures. The version is 0.4.1 before its release.

```bash
python -m benchmarks matrix --scene atelier franka
```

[`benchmarks/`](../benchmarks/README.md) describes the scenes and the tool, so you can measure your own GPU.

## The CPU

Everything runs on the CPU with the same images up to rounding. Use it for tests and for debugging:
create the scene under `wp.ScopedDevice("cpu")`. Rendering uses every core.
