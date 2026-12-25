# Contributing

## Set up

```bash
git clone https://github.com/julien-blanchon/raywarp && cd raywarp
uv sync --all-extras   # also fetches the OptiX headers and the MDL SDK, and compiles loops.cpp
uv run raywarp info
```

You need a C++17 compiler. `loops.cpp` holds the few image loops that NumPy runs slowly when a scene loads.

Then read [how it works](docs/how-it-works.md). It explains the words used below.

| you want to | go to |
| --- | --- |
| find your way in the code | [Where things are](#where-things-are) |
| change how something looks | [Change a kernel](#change-a-kernel-and-see-the-result) |
| add a setting, material input, light, post effect, output, preset, scene or simulator | [Recipes](#recipes) |
| run the right tests | [Tests](#tests) |
| open a pull request | [Before a pull request](#before-a-pull-request) |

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
live/                raywarp-live: keeps a scene open and renders again after an edit
tools/               maintenance scripts
```

A package only imports from the ones before it: `_base` and `cache`, then `settings`, `scene`, `core`,
`formats`, `integrations`, `viewer`. A test checks this. `core` knows no simulator and no file format.

A good place to start reading is `Renderer.eager_frame` in
[`core/pipeline/renderer.py`](raywarp/core/pipeline/renderer.py). It is one frame, with a line for each step.

## Change a kernel and see the result

A kernel is a function that runs on the device, written in Python and compiled by Warp.

1. Find the function. What happens at a hit is in `core/shade/`; what happens to the finished image is in `core/post/`.
   The path of a camera ray, from the first hit to the reflections, is in
   [`thin_fast_rich_programs.py`](raywarp/core/trace/optix/device/thin_fast_rich_programs.py), for both tracers.
   `thin_fast_programs.py` beside it is a shorter version for simple frames with OptiX: a change to the path itself may
   be needed in both.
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

### If a pixel program gets slower

With OptiX, three things cost more than the arithmetic you see:

- **What a program still needs after a ray.** OptiX saves it to memory before each ray and loads it afterwards. Read a
  value again after the ray instead of keeping it. With several rays, write what each one found to memory and add up
  after the last (`_trace_shadow_rays` in `thin_fast_rich_programs.py`).
- **Rays that skip a call.** The GPU runs rays in groups. If some skip a ray that others trace, the group splits, and the
  code that follows runs once for each part. Before long code, let every ray make the call and give those that do not
  need it an empty mask (`make_closest_ray` in `closest.py`).
- **Small acceleration structures of our own shapes.** OptiX builds a slow one from a few hundred custom boxes. Make a
  new shape an instance of the shared unit box, as cylinders and ellipsoids are (`gas.unit_box`).

Time the change on several scenes, with and without moving objects. A gain on one scene is often a loss on another.

## Recipes

Each recipe lists every place to edit. Paths start at `raywarp/` unless they name another folder.

### Add a setting

1. Add a field to its group in `settings/`, with its limits and a line in the docstring. The docs show the first
   sentence of that line.
2. Use it. For light and materials: in `core/build/variants/resolve.py`, which turns settings into what the kernels
   read, then in the kernel. For the finished image: see [post effects](#add-a-post-effect).
3. If it does nothing while another setting is off, add a row to `_NEEDS` in `settings/render.py`.
   `RenderSettings.check` then refuses it and says what to turn on.
4. Run `python tools/settings_table.py --write` to update the table in the docs.

### Add a material input

`material.reflectance` is a small one to follow: search for `material_reflectance`.

For the kernels and `PerWorld(material=[...])`:

1. A `row(...)` in `core/pipeline/frame.py`, with its limits and its neutral value. Randomisation and checks follow from it.
2. Its first values: the dict that `_tables` returns in `core/pipeline/upload/build.py`.
3. A member `material_<name>` of `Materials` and `LayeredMaterials` in `core/shade/materials/material.py`.
4. The same member for the camera's rays, in `core/trace/optix/device/`: `COMMON_MATS_FIELDS` in `thin_fast_common.py`,
   `FastCoatMaterials` in `thin_fast_programs.py`, `RichMaterials` in `thin_fast_rich_programs.py`.
5. The code that reads it: `core/shade/materials/evaluate.py`. Cloth and other flexes read it on their own, in
   `core/shade/materials/flex.py` and in `thin_fast_rich_programs.py`.

For a value that `rw.Material` and scene files can set, also:

6. The field and its limits: `material.py`, `tables.py` and `checks.py` in `scene/model/`, and a row in `COVERAGE` in
   `openpbr.py` there.
7. From the scene to the GPU: `core/pipeline/derive/materials.py`.
8. The formats: `formats/usd/materials/mtlx_direct.py` and `formats/gltf/to_scene.py`.

### Add a light

A new kind of light needs a case in each of these places. To find every line, follow the disk light: search for
`LightKind.DISK`, `LightShape.DISK` and `SHAPE_DISK`.

1. The host light: a `LightKind` in `scene/model/types.py`, a constructor of `Light` in `scene/model/lights.py`, its
   limits in `scene/lighting/checks.py`.
2. What the device gets: a `LightShape` in `_base/types.py`, and `scene/lighting/derive.py`, which turns host lights into
   arrays.
3. The light on a surface, in `core/shade/lights/`: `pack.py` (its radiance), `area.py` (its shape and the points that
   shadow rays go to), `evaluators.py` (its shadow) and `visible.py` (the lamp itself, seen by the camera).
4. Its share of the indirect light: `core/kernels/wf_gi.py`.
5. The formats that have such a light, for example `formats/usd/stage/lux.py`.

`tests/render/test_area_lights.py` holds the checks of the shapes: compare a new one with a numerical integral there.

### Add a post effect

**A change of colour** goes with the other grading, and `grading.saturation` is the one to copy: the field and
`Grading._values` in `settings/imaging.py`, the `Look` struct in `core/post/grading/look.py`, then `grade`, `static_look`
and the `key` of `Grading` in `core/post/grading/transform.py`. The `key` decides when the stored look is made again: a
value missing there has no effect when it changes.

**An effect that reads neighbouring pixels** needs its own kernels. Bloom is the one to copy.

1. Its settings go into `Post` in `settings/surfaces.py`, as in [add a setting](#add-a-setting).
2. An effect on the linear image makes `deferred` in `settings/imaging.py` return true; `deferred_without_auto` in
   `render.py` gives it the setting.
3. The kernels go into `core/post/display/`. `Imaging` in `deferred.py` there runs them; add them to
   `first_frame_kernels` in the same file. `core/pipeline/stages/display.py` holds the order of the steps.
4. An effect of the camera's sensor, after the tone mapper, goes into `settings/sensor.py` and
   `core/post/sensor/effects.py` instead.
5. Add a row to `core/build/variants/explain.py`, and a `Switch` to `core/pipeline/feature_costs.py` with its line in
   [performance](docs/performance.md#turn-off-what-you-do-not-need).

### Add an output

`uv` is a simple one to follow.

1. The request: its name in `OutputKind` in `settings/fields.py`, then a row in `SPECS` and a field of `Outputs` in
   `settings/outputs.py`. If it needs materials or light, add it to `_SHADED` or `_LIT` there.
2. Its memory: a bit, a buffer and a type in `core/kernels/abi/output_layout.py`, with the bit in the group it belongs
   to (`OUT_HITS`, `OUT_RECORDED`). The address is a field of `OutputTable` in `core/kernels/abi/structs.py`, and of
   `RichOutputTable` and its list of names in `core/trace/optix/device/thin_fast_common.py`.
3. The value: `core/kernels/first_hit.py` if it follows from the hit alone. Else `_RICH_SURFACE_AOVS`,
   `_rich_write_surface_aovs` and each call of it in `thin_fast_rich_programs.py`.
4. The result: a field of `RenderOutputs` and its colour space in `core/outputs/render_outputs.py`.
5. The viewer's list in `viewer/display.py`, the table in [cameras](docs/cameras.md#outputs), and
   `python tools/settings_table.py --write`.
6. Ask for it alone. `_surface_aovs_only` in `core/build/variants/resolve.py` turns off what a request without colour does
   not need (clearcoat, fuzz, detail normals), so an output that reads one of them is zero until you keep it on there.
   `test_each_output_alone_equals_the_same_beside_the_others` in `tests/render/test_outputs.py` checks this for every
   output; it fails until its scene shows your value, so give the scene a material with it.

### Add a preset

Add a dict to `settings/presets.py` with the same fields as the others, and its name to `PRESETS`: the command
line and the viewer read that. Export it in `settings/__init__.py` and in raywarp's own `__init__.py`, list it in
`tests/contracts/test_namespace.py`, and add a column to the table in [settings](docs/settings.md#presets) and a line to
`MODES` in `benchmarks/renderers/raywarp.py`.

### Add a simulator or file format

The code that reads one source is called an adapter. The Newton adapter is the one to copy. It has two functions:

- `load(source)` fills an `rw.SceneBuilder` and reports everything it drops or approximates.
- `binding(scene, source)` says which arrays of the simulator's state to read on each frame. A file format has none.

`tests/fixtures/conformance.py` holds the checks that every adapter has to pass.

### Add a scene

- For a **reference image**: a small file in `tests/data/scenes/` and a line in `GOLDEN` in `tests/golden/scenes.py`.
  `uv run pytest tests/golden -k <name> --update-golden` writes the image; look at it.
- For the **benchmark**: a folder with a `scene.toml` ([how](benchmarks/README.md#add-a-scene)). Say where the scene
  comes from and under which licence, then run `python tools/settings_table.py --write` to list it.

## Tests

Run the tests of what you changed. The full suite is slow.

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

The first run compiles many kernels. To run everything on a machine with a GPU, take two steps:

```bash
CUDA_VISIBLE_DEVICES= uv run pytest -n 2                            # everything, on the CPU; tests that need CUDA are skipped
uv run pytest tests/optix_backend tests/render tests/golden -n 2    # these also on the GPU
```

The first step hides the GPU, because many tests build their data on the CPU and fail when Warp picks the GPU.

### Reference images

`tests/golden` renders fixed scenes and compares them with stored images.

```bash
uv run pytest tests/golden -n 2                         # CPU
uv run pytest tests/golden --golden-device cuda:0 --golden-traversal optix
uv run pytest tests/golden --golden-out /tmp/golden     # also save the images
uv run pytest tests/golden --update-golden              # accept the new look
```

If an image changes, look at the old and the new one before you accept it, and say in the commit why it changed.

### Before a pull request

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

- The tests run every Python block of `README.md` and `docs/`, in order. A block that cannot run everywhere starts with
  `# docs: skip (reason)` or `# docs: requires cuda` (or `torch`, `mjlab`, ...).
- Each page answers one question. Start with what the reader can do and an example, put exceptions last.
- Write each fact in one place and link to it.
- Diagrams are SVG files in `docs/figures/` with a dark mode. Look at both modes before you commit.
