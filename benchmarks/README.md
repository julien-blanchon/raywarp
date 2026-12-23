# Benchmark

Measures raywarp and other batch renderers on the same scenes: same camera, resolution, exposure and
output, each renderer in its own environment.

```
benchmarks/
  scenes/<name>/scene.toml   one folder per scene
  renderers/<name>.py        one file per renderer
  results/                   what `run` measured and `report` wrote (not in git)
```

## Use

Needs a checkout with raywarp installed, `uv`, an NVIDIA GPU, and access to the scenes' data (`hf auth login`).

```bash
python -m benchmarks run --renderer raywarp --scene atelier --worlds 1 64 512 --res 512
python -m benchmarks run --renderer newton --scene atelier franka --worlds 1 --res 512 1920x1080
python -m benchmarks costs --scene atelier --worlds 1 64   # raywarp's features one by one: time and image change
python -m benchmarks reference --scene atelier --res 512   # path traced, for the image comparison
python -m benchmarks report                                # results/report/README.md
```

`run` appends one line per measurement to `results/rows.jsonl` and saves world 0's image. Look at the
images, then write `results/review.toml`; only images marked "ok" count in the averages:

```toml
[atelier]
"raywarp balanced" = "ok"
"newton optix" = "the lamps are missing"
```

`costs` takes one feature away from raywarp's balanced preset at a time. Its two parts can run apart:
`--part images` renders and compiles every variant, `--part times` needs the GPU for itself.

`matrix` measures raywarp alone over every scene: 1 to 4096 worlds, 128x128 to 3840x2160, native and
upscaled, two cameras, more outputs. It is the speed check of a change:

```bash
python -m benchmarks matrix --quick                     # 1, 64 and 512 worlds at 512x512: every decision; without --quick: all; --worlds, --res: only those
python -m benchmarks matrix-report --baseline 1a2b3c4   # tables, what scales badly, what got slower than that commit
```

Run it twice when kernels changed: the first run compiles, only the last row of a cell counts. A cell
that does not fit in memory is followed by the largest half, quarter, ... of its worlds that does.
`--files TABLE` measures one world of every scene file in a table instead.

`temporal` checks that the image stays calm: short films (nothing moves, the camera pans or circles,
objects move, the world restarts, an object is lifted and put back, a light changes), native and
upscaled, against raywarp's own image with 64 samples per pixel:

```bash
python -m benchmarks temporal --scene atelier franka --worlds 1 64 --baseline 1a2b3c4   # exit code 1: less calm than that commit
```

It writes one video per scene, `results/temporal/<commit>/<scene>-native-1w-world0.mp4`: raywarp left,
the 64 samples right, and below them the place that differs most, enlarged. Watch it for trails,
sparkle and crawling. The numbers cover only the films with a still camera.

| Column | What it means, in display levels of 255 |
|---|---|
| Mean, 99.9th | how far a pixel's change from one frame to the next is from the true change |
| Sparks per frame | pixels where that is more than 32 |
| Old episode | how far the first frames after a restart are from those of a new renderer; 0 is right |

## Add a scene

Create `scenes/<name>/scene.toml`; copy [atelier's](scenes/atelier/scene.toml). `data` is the folder of the
files on Hugging Face or in this checkout, `[files]` names them, `original` is the format the scene was made in. An optional
`usd_batch` is the same scene with smaller textures, used for more than one world. Then
`python -m benchmarks export --scene <name>` writes the missing one of USD and MJCF. A `blend` file is
needed only for `reference`. `[motion]`, `[contact]` and `[lamp]` say what `temporal`
moves, lifts and switches; [details](scenes/details/scene.toml) has all three. Scenes are looked up in `$RAYWARP_SCENES/<name>`, else in
`~/.cache/raywarp/scenes/<name>`, downloaded on first use.

## Add a renderer

Create `renderers/<name>.py`; copy [mujoco_warp.py](renderers/mujoco_warp.py). It has three parts: a
`# /// script` header with its packages, `MODES` (each mode and what it draws), and `load(job)`, which
returns how to render, how to wait for the GPU and how to read an image.

## Before you publish

A renderer's licence may restrict sharing benchmark results. OVRTX's does: keep its numbers and images to
yourself unless NVIDIA agrees in writing.

## How it is measured

- One process per measurement. 40 warm-up frames, then the median of three intervals of about one second,
  each ended by a GPU synchronisation. Images stay on the GPU.
- Every world has its own camera, moved by about 3 cm from the scene's; world 0 is the scene's own.
- Memory is the peak of the whole device minus what was in use before, so nothing else may use the GPU.
- Poses are fixed, but renderers that read them from a simulator do so every frame, and update their
  ray-tracing structures.

## Where the scenes differ

- In a scene with glass, measure OVRTX in its mode `glass` too: it follows more bounces.
- The MJCF exported from a USD scene has only base colours and base colour textures, point, spot and
  directional lights in place of area lights, a constant ambient light in place of the sky, and no glass.
- The USD exported from an MJCF scene has the same geometry, colours and lights; the ambient light becomes a
  uniform sky, which is visible behind the scene.
