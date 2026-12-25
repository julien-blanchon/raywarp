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

`costs` turns off one feature of raywarp's balanced preset at a time, with the switches of
`raywarp profile --features`. Its two parts can run apart:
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

`robots` measures small images over many worlds, as in robot learning: MuJoCo Warp swings an arm in every
world at another moment and raywarp draws it, with the physics step in the time and without:

```bash
python -m benchmarks robots                                    # atelier and franka, FAST and BALANCED, 128x128, 64 to 16384 worlds
python -m benchmarks robots --mode quality fast-no-shadows    # other presets, or one without its shadows
python -m benchmarks robots-report                             # images per second, memory, the peak, what each preset draws
```

A row is an error when the arm did not move, the image did not change, or it is blank. A preset stops at the
first number of worlds that does not fit. The first run compiles: run it twice.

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

## Scenes

<!-- benchmark-scenes:begin (generated: python tools/settings_table.py --write) -->
| scene | what it is | licence | source |
| --- | --- | --- | --- |
| `atelier` | Franka Atelier: a robotics workshop in the evening sun, two arms, a robot dog, glassware | CC BY 4.0 (own scene); CC0 assets (Poly Haven) and MuJoCo Menagerie robots, see LICENSE.md and ATTRIBUTION.md in the data | raywarp |
| `bistro` | Bistro: a Paris street with 97 lamps, by day under a cloudy sky | CC-BY-4.0 (Amazon Lumberyard, NVIDIA ORCA); sky CC0-1.0 (Poly Haven) | [github.com](https://github.com/zeux/niagara_bistro) |
| `blender_classroom` | Classroom by Christophe Seux: a dim room lit through its windows | CC0-1.0 | [blender.org](https://www.blender.org/download/demo-files/) |
| `details` | Details: a mirror, thin bars, a screen with small text and glass, which temporal filters find hard | CC0-1.0, made for this benchmark | raywarp |
| `franka` | Franka Panda over a plain floor with three cubes: the common robot-learning view | Apache-2.0 (robot: MuJoCo Menagerie, franka_emika_panda) | [github.com](https://github.com/google-deepmind/mujoco_menagerie) |
| `glass` | A glass pane in the sun, stacked colour panes and cutout leaves | own test scene | raywarp |
| `isaac_hospital` | Isaac Sim's hospital: corridors and rooms with furniture | NVIDIA Isaac Sim assets, for local use: not redistributed | [docs.isaacsim.omniverse.nvidia.com](https://docs.isaacsim.omniverse.nvidia.com/latest/assets/usd_assets_environments.html) |
| `isaac_warehouse` | Isaac Sim's full warehouse: racks, pallets and ceiling lamps | NVIDIA Isaac Sim assets, for local use: not redistributed | [docs.isaacsim.omniverse.nvidia.com](https://docs.isaacsim.omniverse.nvidia.com/latest/assets/usd_assets_environments.html) |
| `layered_glass` | Solid refractive glass | own test scene | raywarp |
| `loading_yard` | Loading yard: the yard of an industrial building after rain, low sun, a robot dog and a fallen drum | CC BY 4.0 (own scene); CC0 assets (Poly Haven) and a MuJoCo Menagerie robot, see LICENSE.md and ATTRIBUTION.md in the data | raywarp |
| `lobby_city` | A residential lobby with large windows, under a city sky | NVIDIA OpenUSD sample dataset (Residential Lobby); sky CC0-1.0 (Poly Haven) | [developer.nvidia.com](https://developer.nvidia.com/usd) |
| `mega_warehouse` | Mega warehouse: eight 100 m aisles with racks to 10 m at night, 230 lamps, 27,712 instances | CC BY 4.0 (own scene); CC0 assets (Poly Haven) and a MuJoCo Menagerie robot, see LICENSE.md and ATTRIBUTION.md in the data | raywarp |
| `morning_kitchen` | Morning kitchen: a family kitchen in the sun of a garden door, a Franka arm at the table | CC BY 4.0 (own scene); CC0 assets (Poly Haven, ambientCG) and a MuJoCo Menagerie robot, see LICENSE.md and ATTRIBUTION.md in the data | raywarp |
| `old_attic` | Old Attic: a cluttered attic of furniture, cloth and toys in low window light | NVIDIA Omniverse sample content, for local use | [docs.omniverse.nvidia.com](https://docs.omniverse.nvidia.com/usd/latest/usd_content_samples/sampled_assets.html) |
| `polyhaven_apartment` | An apartment furnished with Poly Haven models | CC0-1.0 | [polyhaven.com](https://polyhaven.com) |
| `sponza` | Intel's New Sponza: a courtyard with columns under a low sun and a sky | CC-BY-4.0 (Intel Corporation, Intel Graphics Research Samples) | [intel.com](https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html) |
| `titration_bench` | Titration bench: a windowless teaching lab full of glassware, four ceiling panels, one task lamp, a Franka arm | CC0-1.0 (own scene and Poly Haven) and a MuJoCo Menagerie robot (Apache-2.0), see LICENSE.md and ATTRIBUTION.md in the data | raywarp |
| `unitree_g1` | Unitree G1 humanoid on a checker floor | BSD-3-Clause (MuJoCo Menagerie, unitree_g1) | [github.com](https://github.com/google-deepmind/mujoco_menagerie) |
<!-- benchmark-scenes:end -->

"raywarp" as the source means that the scene was made for this project. The files of the scenes are not in this
repository, except the small test scenes: raywarp's own scenes, `franka` and `polyhaven_apartment` download from the public
bucket [raywarp-assets](https://huggingface.co/buckets/blanchon/raywarp-assets/tree/scenes).

## Add a scene

Create `scenes/<name>/scene.toml`; copy [atelier's](scenes/atelier/scene.toml). `data` is the folder of the
files on Hugging Face or in this checkout, `[files]` names them, `original` is the format the scene was made in. An optional
`usd_batch` is the same scene with smaller textures, used for more than one world. Then
`python -m benchmarks export --scene <name>` writes the missing one of USD and MJCF. A `blend` file is
needed only for `reference`. `[robot]` names the arm that `robots` moves in a USD scene. `[motion]`, `[contact]` and `[lamp]` say what `temporal`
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
