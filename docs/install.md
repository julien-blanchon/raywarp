# Install and setup

```bash
pip install "raywarp[mujoco]"   # Python 3.12 or newer; pick your extras below
raywarp info                    # GPU, driver, OptiX, which tracer will run, cache folders
raywarp warmup                  # once per machine: compiles every GPU program
```

## Packages

| install | adds |
| --- | --- |
| `raywarp` | the renderer, the viewer, and scenes from glTF files or built in Python |
| `raywarp[mujoco]` | MuJoCo and MuJoCo Warp, from 3.11 to 4.0 |
| `raywarp[newton]` | Newton, with its MuJoCo solver |
| `raywarp[usd]` | OpenUSD, MaterialX and OpenEXR, to read USD stages |
| `raywarp[video]` | video encoding on the GPU (NVENC). Recording also needs the `ffmpeg` command. |
| `raywarp[all]` | all of the above |

mjlab and Isaac Lab fix the versions of other packages, so install them together with raywarp:
[mjlab](robotics.md#mjlab), [Isaac Lab](robotics.md#isaac-lab).

Wheels exist for Linux x86_64, Linux aarch64 and macOS arm64 (CPU only). MaterialX has no wheel for
Linux aarch64, so `raywarp[usd]` builds it there and needs a C++ compiler
(`apt install build-essential libx11-dev libxt-dev libgl-dev doxygen`).

To install from a checkout, see [CONTRIBUTING.md](../CONTRIBUTING.md).

## Which GPU runs what

raywarp has two ray tracers under the same renderer. `performance.traversal="auto"`, the default,
picks one:

| hardware | tracer |
| --- | --- |
| NVIDIA GPUs with RT cores (RTX cards, T4, A10G, L4, L40S, RTX PRO) | OptiX. It is part of the NVIDIA driver; R580 or newer is needed. |
| NVIDIA GPUs without RT cores (A100, H100, H200) | raywarp's software tracer |
| CPU | the software tracer. Good for tests and debugging, far too slow for training. |

Both give the same image up to rounding. If OptiX cannot run on a GPU with RT cores, raywarp raises
and says why; it does not switch silently. A scene with a rope (a MuJoCo flex of dimension 1) raises
there too, because OptiX cannot trace it. To use the software tracer there on purpose, set
`performance.traversal="software"` and prepare it once with `raywarp warmup`.

## The one-time setup

<p align="center"><img src="figures/setup.svg" alt="raywarp warmup compiles every program once and stores the result on disk; every later run loads it from there" width="100%"></p>

`raywarp warmup` compiles every GPU program raywarp has, for the GPU of this machine, and stores the
result on disk. A release brings its OptiX programs compiled; the rest takes about 1 minute with 23 CPU cores,
and an estimated 1.5 minutes with 8 cores and 3 minutes with 4. A checkout compiles the OptiX programs too, which
takes about 2.5 minutes with 23 cores. The list is the same for every scene, resolution, setting and
number of worlds. A second `raywarp warmup` ends at once.

With OptiX one step remains. The NVIDIA driver turns a program into machine code the first time a kind of
scene and settings needs it, so the first image of a new combination takes about 3 to 12 seconds. The result is
stored on disk too, and later runs load it. Another resolution or number of worlds is not a new combination; another
preset, kind of camera, or list of what varies per world can be.

If you skip it, the first run compiles what it needs and takes longer. You need to run it again after
upgrading raywarp, Warp or the NVIDIA driver, or on another type of GPU.

- **Containers:** run `raywarp warmup` once on the target GPU with both cache folders on a
  mounted volume. An image build usually has no GPU, so it can only prepare the CPU programs
  (`raywarp warmup --device cpu`).
- **Warp:** raywarp runs on warp-lang 1.18.0, 1.20.0 and 1.20.1, the releases its OptiX programs are compiled for.
  Another version raises on import.
- **Clusters without internet:** warm one node and copy both cache folders to the nodes with the same
  GPU and driver. Rendering never uses the network.

The first render of a new *scene* still does work of its own: it uploads the scene, compresses its
textures and bakes its indirect light. The results are cached too, so the second run is quicker.
To do this before a training job, call `Renderer.warm` with the arguments of the run:

```python
import mujoco
import mujoco_warp as mjw

import raywarp as rw
import raywarp.integrations.mujoco

mjm = mujoco.MjModel.from_xml_string("""
<mujoco><worldbody>
  <light pos="0 0 2" dir="0 0 -1"/><geom type="plane" size="2 2 0.1"/>
  <camera name="cam" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.9"/>
</worldbody></mujoco>""")
m = mjw.put_model(mjm)
scene = rw.integrations.mujoco.scene(mjm, m)
d = mjw.make_data(mjm, nworld=2)
mjw.forward(m, d)
warm = rw.Renderer.warm(scene, nworld=2, cameras=["cam"], resolution=(32, 24), settings=rw.RenderSettings(), sim=d)
print(warm.result())  # it runs in the background; result() waits for it
```

## Caches

| folder | holds |
| --- | --- |
| `~/.cache/raywarp`, or `$RAYWARP_CACHE_DIR` | compiled OptiX programs, converted scenes (`.rayw`), textures, baked light |
| `~/.cache/warp` | the kernels Warp compiles |

raywarp keeps its scenes, textures and bakes under 20 GB by deleting the ones used least recently, and
the bakes alone (light, ray tracing structures) under 5 GB. It never deletes compiled programs.
`raywarp cache info` prints the sizes and `raywarp cache prune --max-gb 5` trims by hand.
`RAYWARP_CACHE_DIR=""` turns the cache off.

## Command line

`raywarp COMMAND --help` lists every option.

| command | what it does |
| --- | --- |
| `raywarp info` | shows the GPU, driver, OptiX, Warp and the cache folders |
| `raywarp warmup [--device cuda:0]` | the one-time setup |
| `raywarp view SCENE...` | opens the viewer |
| `raywarp record SCENE OUT.mp4` | films a scene with an orbiting camera ([video](recording.md)) |
| `raywarp profile SCENE` | shows where the frame time and the memory go; with `--features`, what each effect costs ([performance](performance.md)) |
| `raywarp prepare IN.usd [-o OUT.rayw]` | converts a USD stage once, so that it loads quickly |
| `raywarp convert IN.glb OUT.xml` | converts a glTF model to MJCF, with its meshes and textures |
| `raywarp cache info`, `raywarp cache prune --max-gb N` | shows or trims the cache |

`SCENE` is a `.rayw`, USD, glTF or MJCF file.

### The viewer

`raywarp view` runs on the GPU machine and shows the scene in a browser. You can move the camera,
change any setting, switch between the output images and read the frame time.

```bash
raywarp view robot/scene.xml helmet.glb --scenes-dir ~/scenes
```

It prints an address that contains a token. It only listens on the machine itself, so from a laptop
forward the port and open the printed address there:

```bash
ssh -N -L 8080:127.0.0.1:8080 user@gpu-host
```

Drag to look around, `W A S D` to move, `Q` and `E` for down and up, the wheel for the speed, `H` to go back to
the first view. Useful options: `--base fast`, `--size 1280x720`, `--port 0` (any free port).
