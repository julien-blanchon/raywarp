# Install and setup

```bash
pip install "raywarp[mujoco]"   # Python 3.12 or newer; other extras below
raywarp info                    # GPU, driver, OptiX, the tracer that will run, cache folders
raywarp warmup                  # once per machine: compiles the GPU programs
```

Then render a first image with the [quickstart](quickstart.md).

## Choose the packages

| install | adds |
| --- | --- |
| `raywarp` | the renderer, the viewer, and scenes from glTF files or built in Python |
| `raywarp[mujoco]` | MuJoCo and MuJoCo Warp, from 3.11 to 4.0 |
| `raywarp[newton]` | Newton, with its MuJoCo solver |
| `raywarp[usd]` | OpenUSD, MaterialX and OpenEXR, to read USD files |
| `raywarp[video]` | video encoding on the GPU. Recording also needs the `ffmpeg` command. |
| `raywarp[all]` | all of the above |

- **mjlab, Isaac Lab:** they fix the versions of other packages, so install them in one command with raywarp:
  [mjlab](robotics.md#mjlab), [Isaac Lab](robotics.md#isaac-lab).
- **Systems:** there are wheels for Linux x86_64, Linux aarch64 and macOS arm64 (CPU only).
- **Linux aarch64 with `[usd]`:** MaterialX has no wheel there and is built during the install. It needs a C++
  compiler: `apt install build-essential libx11-dev libxt-dev libgl-dev doxygen`.
- **Warp:** raywarp runs on warp-lang 1.18.0, 1.20.0 and 1.20.1, the releases its OptiX programs are compiled for.
  Another version raises on import.
- **From a checkout:** see [CONTRIBUTING.md](../CONTRIBUTING.md#set-up).

## Which GPU runs what

raywarp has two ray tracers. Both give the same image up to rounding, and by default raywarp picks the one
that suits the hardware:

| hardware | tracer |
| --- | --- |
| NVIDIA GPUs with RT cores (RTX cards, T4, A10G, L4, L40S, RTX PRO) | OptiX. It is part of the NVIDIA driver; R580 or newer is needed. |
| NVIDIA GPUs without RT cores (A100, H100, H200) | raywarp's software tracer |
| CPU | the software tracer. Good for tests and debugging, far too slow for training. |

If OptiX cannot run on a GPU with RT cores, raywarp raises and says why. It never switches on its own.

To use the software tracer on such a GPU, compile its programs once with `raywarp warmup --software`, then set
`performance.traversal="software"`. You need this for scenes with a rope (a MuJoCo flex of dimension 1), which
OptiX cannot trace.

## The one-time setup

Run `raywarp warmup` once after installing, on the machine that will render. It compiles raywarp's GPU programs and
stores them on disk, so that your first run does not wait for them.

<p align="center"><img src="figures/setup.svg" alt="raywarp warmup compiles the programs for this GPU once and stores them on disk; every later run loads them from there" width="100%"></p>

| | 16 CPU cores | 8 CPU cores |
| --- | ---: | ---: |
| a release, which brings its OptiX programs compiled | 1 min 25 s | 2 min 25 s |
| a checkout | 2 min 40 s | about 4 min 30 s |

**Run it again** after you upgrade raywarp, Warp or the NVIDIA driver, add a simulator, or move to another type of GPU.
If nothing changed, it ends at once. If you skip it, the first run compiles what it needs and takes longer.

**What it covers.** Every scene, resolution, number of worlds and setting, with two exceptions:

| exception | what to do |
| --- | --- |
| the software tracer on a GPU that has OptiX (`performance.traversal="software"`) | add its pixel programs with `raywarp warmup --software`; it takes several minutes. Without OptiX they are always included. |
| `performance.scene_compile=True` | nothing: the first image of each new scene waits while its own programs compile ([compile for one scene](performance.md#compile-for-one-scene)) |

**Containers.** Run it once on the target GPU, with both [cache folders](#where-files-are-stored) on a mounted volume.
An image build usually has no GPU, so it can only prepare the CPU programs (`raywarp warmup --device cpu`).

**Clusters without internet.** Run it on one node and copy both cache folders to the nodes with the same GPU and
driver. Rendering never uses the network.

### Prepare a scene before a training job

The first render of a new *scene* has work of its own: it uploads the scene, compresses its textures and bakes its
indirect light. The results are stored too, so the second run is quicker. To do this work before a training job, call
`Renderer.warm` with the arguments of the run:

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

## Where files are stored

| folder | holds |
| --- | --- |
| `~/.cache/raywarp`, or `$RAYWARP_CACHE_DIR` | compiled OptiX programs, converted scenes (`.rayw`), textures, indirect light |
| `~/.cache/warp` | the other compiled programs, stored by Warp |

raywarp deletes the scenes, textures and indirect light used least recently, to stay under 20 GB. It never
deletes compiled programs. `raywarp cache info` prints the sizes, and `raywarp cache prune --max-gb 5` trims by
hand. `RAYWARP_CACHE_DIR=""` turns the raywarp folder off; `raywarp warmup` then refuses to run.

## Command line

`SCENE` is a `.rayw`, USD, glTF or MJCF file. `raywarp COMMAND --help` lists every option.

| command | what it does |
| --- | --- |
| `raywarp info` | shows the GPU, driver, OptiX, Warp and the cache folders |
| `raywarp warmup` | the [one-time setup](#the-one-time-setup) |
| `raywarp view SCENE...` | opens the [viewer](#the-viewer) |
| `raywarp record SCENE OUT.mp4` | films a scene with an orbiting camera ([video](recording.md)) |
| `raywarp profile SCENE` | shows where the frame time and the memory go ([performance](performance.md)) |
| `raywarp prepare IN.usd` | converts a USD file to `IN.rayw`, which loads quickly |
| `raywarp convert IN.glb OUT.xml` | converts a glTF model to MJCF, with its meshes and textures |
| `raywarp cache info`, `raywarp cache prune --max-gb N` | shows or trims the stored files |

### The viewer

`raywarp view` shows a scene in your browser. You can move the camera, change any setting, switch between the
output images and read the frame time.

```bash
raywarp view robot/scene.xml helmet.glb --scenes-dir ~/scenes
```

It prints an address with a token; open that address. If the GPU is in another machine, forward the port first,
then open the printed address on your laptop:

```bash
ssh -N -L 8080:127.0.0.1:8080 user@gpu-host
```

| control | does |
| --- | --- |
| drag | look around |
| `W` `A` `S` `D`, `Q` and `E` | move; down and up |
| wheel | how fast you move |
| `H` | back to the first view |

Useful options: `--base fast` (the preset), `--size 1280x720`, `--port 0` (any free port).
