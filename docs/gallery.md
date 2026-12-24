# Gallery

What raywarp can render, with the script that made each image. The scripts are in
[`examples/demos/`](../examples/demos/). Run them from a checkout with `pip install "raywarp[all]"`:

```bash
python examples/demos/robot_multicam.py --worlds 4 --size 1280x720 --out robot_multicam.mp4
```

- **Every script** takes `--device`, `--worlds`, `--size`, `--frames` and `--out`.
- **Another scene:** scripts that show a scene take `--scene`, with a file or one of `franka`, `showcase` and `sponza`
  (downloaded on first use).
- **Without a GPU:** add `--device cpu --worlds 2 --size 96x64 --frames 3`. The first run compiles, which can take some
  minutes.

<p align="center"><img src="images/gallery.webp" alt="A robot dog on a wet concrete floor beside a workbench" width="100%"></p>

The atelier, raywarp's reference scene, with `rw.QUALITY`.

## Robots and batches

| | |
| --- | --- |
| <img src="images/demos/newton_usd_robots.webp" alt="USD robots in Newton" width="100%"><br>**USD robots in Newton.** A USD robot copied to 16 worlds, with the materials of the file.<br>`examples/demos/newton_usd_robots.py --worlds 16` | <img src="images/demos/newton_falling_objects.webp" alt="Falling objects" width="100%"><br>**Falling objects.** Newton rigid bodies, other shapes and colours in every world.<br>`examples/demos/newton_falling_objects.py --worlds 16` |
| <img src="images/demos/newton_headless_viewer.webp" alt="A Newton example without a window" width="100%"><br>**A Newton example without a window.** Newton's own `basic_shapes` example, drawn by raywarp.<br>`examples/demos/newton_headless_viewer.py` | <img src="images/demos/robot_multicam.webp" alt="Four cameras per world" width="100%"><br>**Four cameras per world.** A Panda arm seen from the front, side, top and wrist.<br>`examples/demos/robot_multicam.py --worlds 4` |
| <img src="images/demos/parallel_worlds.webp" alt="Many worlds in one call" width="100%"><br>**Many worlds in one call.** 256 worlds of one scene.<br>`examples/demos/parallel_worlds.py --worlds 256` | <img src="images/demos/batch_mask.webp" alt="Only some worlds" width="100%"><br>**Only some worlds.** `render(active=ids)`: the other worlds keep their last image.<br>`examples/demos/batch_mask.py --worlds 16` |
| <img src="images/demos/domain_randomisation.webp" alt="Randomisation" width="100%"><br>**Randomisation.** Colours, lights and cameras that change twice a second.<br>`examples/demos/domain_randomisation.py --worlds 16` | <img src="images/demos/compare.webp" alt="Side by side with MuJoCo" width="100%"><br>**Side by side with MuJoCo.** The same simulation in raywarp, MuJoCo Warp and MuJoCo's OpenGL renderer. Set `MUJOCO_GL=egl`.<br>`examples/demos/compare_renderers.py` |

## Light, materials and scenes

| | |
| --- | --- |
| <img src="images/demos/material_studio.webp" alt="Materials" width="100%"><br>**Materials.** Rows of plastic, metal, clear coat and glass under a studio sky.<br>`examples/demos/material_studio.py` | <img src="images/demos/before_after_gi.webp" alt="One setting off and on" width="100%"><br>**One setting off and on.** Here the indirect light; `--setting` takes any field.<br>`examples/demos/before_after.py --setting gi` |
| <img src="images/demos/daylight_timelapse.webp" alt="A day in eight seconds" width="100%"><br>**A day in eight seconds.** The sun moves over Sponza.<br>`examples/demos/daylight_timelapse.py` | <img src="images/demos/sponza_flythrough.webp" alt="Fly-through" width="100%"><br>**Fly-through.** A camera path through the full Sponza scene.<br>`examples/demos/sponza_flythrough.py` |
| <img src="images/demos/scene_tour.webp" alt="Scene after scene" width="100%"><br>**Scene after scene.** Several scenes in one run, one renderer each.<br>`examples/demos/scene_tour.py` | <img src="images/demos/gltf_asset.webp" alt="A glTF model" width="100%"><br>**A glTF model.** A Khronos sample with clear coat, cloth and glass.<br>`examples/demos/gltf_asset.py` |

## Cameras, labels and sensors

| | |
| --- | --- |
| <img src="images/demos/ground_truth.webp" alt="Labels" width="100%"><br>**Labels.** Colour, depth, segmentation, normals, object coordinates and motion from one render.<br>`examples/demos/ground_truth.py` | <img src="images/demos/camera_models.webp" alt="Lenses" width="100%"><br>**Lenses.** Pinhole, orthographic, fisheye and an OpenCV lens.<br>`examples/demos/camera_models.py` |
| <img src="images/demos/sensor_effects.webp" alt="Sensor effects" width="100%"><br>**Sensor effects.** Noise, vignette, rolling shutter and motion blur.<br>`examples/demos/sensor_effects.py --worlds 4` |  |

## Credits

- **Atelier**: raywarp's own scene, with CC0 models, textures and sky from
  [Poly Haven](https://polyhaven.com), and the robots below.
- **Robots** from [MuJoCo Menagerie](https://github.com/google-deepmind/mujoco_menagerie): Franka Emika Panda, SO-ARM100 and
  Shadow Hand (Apache-2.0); Unitree Go2 (BSD-3-Clause, Unitree Robotics).
- **Sponza**: New Sponza by Intel Corporation,
  [CC BY 4.0](https://www.intel.com/content/www/us/en/developer/topic-technology/graphics-research/samples.html).
- **Newton examples** (`cartpole.usda`, `bunny.usd`, `basic_shapes`): the Newton project, Apache-2.0.
- **glTF model**: Khronos sample `ToyCar` by Guido Odendahl, CC0 1.0.
- Everything else: raywarp's own test scenes, Apache-2.0.
