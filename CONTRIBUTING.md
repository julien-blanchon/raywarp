# Contributing

## Set up

```bash
git clone https://github.com/julien-blanchon/raywarp && cd raywarp
uv sync --all-extras   # also fetches the OptiX headers and the MDL SDK
uv run raywarp info
```

Read [how it works](docs/how-it-works.md) first. It explains the words used below.

## Where things are

```text
raywarp/
  _base/, cache/     shared types; the disk caches
  settings/          RenderSettings: one file per group, and the presets
  scene/             the host Scene, in NumPy: model, images, lights, SceneBuilder
  core/              the renderer
    pipeline/        Renderer, the frame, upload, textures, per-world tables
    trace/           the two tracers. optix/device/ holds the pixel programs of both; accel/ is the software tracer's tree
    shade/           code on the device: materials, lights, shadows, indirect light
    kernels/         the kernels that both tracers share
    post/            after the trace: temporal filter, exposure, tone mapping, sensor effects
    outputs/         the output arrays, labels, point clouds, boxes
    sensors/         LiDAR
    build/           from settings to programs, and the list of programs that warmup compiles
  formats/           usd, gltf
  integrations/      mujoco, newton, isaaclab, mjlab; the order of Torch's and Warp's GPU work
  viewer/, cli/, video/
tests/               one folder per area
benchmarks/          the benchmark tool and its scenes
examples/            small scripts, and the demos of the gallery
tools/               maintenance scripts
```

A package only imports from the ones before it: `_base` and `cache`, then `settings`, `scene`, `core`,
`formats`, `integrations`, `viewer`. A test checks this. `core` knows no simulator and no file format.

A good place to start reading is `Renderer.eager_frame` in
[`core/pipeline/renderer.py`](raywarp/core/pipeline/renderer.py). It is one frame, with a line for each step.

## Change a kernel and see the result

1. Find the function. What happens at a hit is in `core/shade/`; what happens to the finished image is in `core/post/`.
   The path of a camera ray, from the first hit to the reflections, is in
   [`thin_fast_rich_programs.py`](raywarp/core/trace/optix/device/thin_fast_rich_programs.py), for both tracers. There are
   two more versions of it: `thin_fast_programs.py` beside it, for simple frames with OptiX, and
   `core/trace/optix/wavefront.py`, for a few rare settings with either tracer. A change to the path itself may be needed
   in all three.
2. Edit it and run a small scene:

   ```bash
   uv run python examples/mujoco_render.py --device cpu
   ```

   Warp compiles what you changed, and only that. On the CPU this takes seconds to a few minutes, depending on
   the program.
3. Look at a bigger scene in the viewer: `uv run raywarp view scene.usd`. Restart it after an edit.
4. Check a GPU of each kind if you can. The CPU and GPUs without RT cores use the software tracer. RTX GPUs use OptiX, or the
   software tracer with `performance.traversal="software"`.
5. Compare the reference images (below) and measure the time.

### Add a setting

Add a field to its group in `raywarp/settings/`, with a docstring and its limits. Use it in
`core/build/variants/resolve.py`, which turns settings into what the kernels read, then in the kernel. Then run
`python tools/settings_table.py --write` to update the table in the docs. A setting that has no
effect together with another one must be refused by `RenderSettings.check`.

### Add a material input

Add a row to the table in `core/pipeline/frame.py`, a member with the same name in
`core/shade/materials/material.py`, and the code that reads it. Randomisation, checks and
defaults follow from the row.

### Add a source

An adapter has two functions. `load(source)` fills an `rw.SceneBuilder` and reports everything it drops
or approximates. `binding(scene, source)` returns the arrays of a simulator state on each frame. The Newton adapter is the
one to copy. `tests/fixtures/conformance.py` holds the checks that every adapter has to pass.

## Tests

Run the tests of what you changed, not all of them:

```bash
uv run pytest tests/render/test_shadows.py -n 2
uv run pytest tests/tooling/test_docs.py -k quickstart
```

| folder | tests |
| --- | --- |
| `tests/unit` | single parts |
| `tests/render` | small renders, one file per feature |
| `tests/golden` | reference images |
| `tests/optix_backend` | OptiX; most of them need an RTX GPU |
| `tests/adapters` | one folder per simulator or format |
| `tests/contracts` | the API, imports, types, and rules for the code |
| `tests/tooling` | docs, examples, command line, viewer |

The first run compiles many kernels and is slow. The full suite takes two steps on a machine with a GPU:

```bash
CUDA_VISIBLE_DEVICES= uv run pytest -n 2                            # everything, on the CPU; tests that need CUDA are skipped
uv run pytest tests/optix_backend tests/render tests/golden -n 2    # these also on the GPU
```

Hide the GPU for the first step. With a GPU as Warp's default device, about a hundred tests fail, because they
build their data on the CPU.

**Reference images.** `tests/golden` renders fixed scenes and compares them with stored images.

```bash
uv run pytest tests/golden -n 2                         # CPU
uv run pytest tests/golden --golden-device cuda:0 --golden-traversal optix
uv run pytest tests/golden --golden-out /tmp/golden     # also save the images
uv run pytest tests/golden --update-golden              # accept the new look
```

If an image changes, look at the old and the new one before you accept it, and say in the commit why it changed.

**Before a pull request:**

```bash
uv run ruff check && uv run ruff format --check
uv run pyrefly check
uv run pytest tests/contracts
```

CI runs ruff, pyrefly and the contract tests. It does not run the rest, so run the tests you affected yourself.

## Rules for the code

- One way to do each thing. No fallbacks and no compatibility layers: when something is replaced, the
  old version goes.
- Errors are loud. Something that cannot work raises and says how to fix it.
- Arrays have shape types, and functions with several arguments take them by keyword.
- Nothing in a frame may copy to the host or wait for the GPU. Only the bake of the indirect light may.
- Comments say why, not what. Names use US spelling; the docs use British spelling.
- A bug fix comes with a test that fails without it.
- Two spaces, 128 columns; ruff formats.

## Benchmarks

```bash
uv sync --all-extras --group bench
uv run python -m benchmarks run --renderer raywarp --scene atelier --worlds 1 64 512 --res 512
uv run python -m benchmarks costs --scene atelier --worlds 64   # what each effect costs and changes
uv run python -m benchmarks report
uv run python -m benchmarks matrix --quick                      # raywarp alone on every scene: the speed check of a change
uv run python -m benchmarks temporal --scene atelier franka     # whether the image stays calm over time
```

[`benchmarks/README.md`](benchmarks/README.md) says how the measurements are made. Use a GPU that nothing else is using.
Always look at the images too: a fast wrong image is not a result. A number in the docs needs the
command, the GPU and the version that produced it.

For one renderer on your own scene, `raywarp profile` is quicker.

## Docs

The tests run every Python block of `README.md` and `docs/`, in order, on the CPU. A block that cannot run there starts with
`# docs: skip (reason)` or `# docs: requires cuda`. Keep pages short, and write each fact in one place.
Diagrams are SVG files in `docs/figures/` with a dark mode; look at both before you commit.
