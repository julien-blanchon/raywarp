# raywarp

raywarp renders the cameras of thousands of simulated worlds at once, on one GPU. It is a physically
based ray tracer for robot learning, written in Python on [NVIDIA Warp](https://github.com/NVIDIA/warp)
and OptiX.

- **In:** simulations in MuJoCo Warp, Newton and Isaac Lab; scenes in USD, glTF and MJCF.
- **Out:** colour, depth, segmentation and other labels, as arrays on the GPU that torch and JAX read
  without a copy.

<p align="center"><img src="docs/images/atelier.webp" alt="A brick workshop in the evening sun with a robot arm on a table and a robot dog, rendered by raywarp" width="100%"></p>

## Install

```bash
pip install "raywarp[mujoco]"   # or [newton], [usd], [video], [all]; Python 3.12 or newer
raywarp info                    # shows the GPU, the driver and the ray tracer that will run
raywarp warmup                  # once per machine: compiles the GPU programs
```

raywarp runs on NVIDIA GPUs with or without RT cores, and on the CPU for tests. GPUs with RT cores
need driver R580 or newer. Details: [install and setup](docs/install.md).

## First image

```python
import mujoco
import mujoco_warp as mjw
from PIL import Image

import raywarp as rw
import raywarp.integrations.mujoco

mjm = mujoco.MjModel.from_xml_string("""
<mujoco><worldbody>
  <light pos="0 0 2" dir="0 0 -1"/>
  <geom type="plane" size="2 2 0.1"/>
  <body pos="0 0 0.3"><freejoint/><geom type="sphere" size="0.2" rgba="0.8 0.3 0.2 1"/></body>
  <camera name="front" pos="0 -2 1" xyaxes="1 0 0 0 0.45 0.9"/>
</worldbody></mujoco>""")
m = mjw.put_model(mjm)
d = mjw.make_data(mjm, nworld=4)

scene = rw.integrations.mujoco.scene(mjm, m)
r = rw.Renderer(scene, nworld=4, cameras=["front"], resolution=(128, 96))
mjw.step(m, d)
rgb = r.render(d).rgb  # (4 worlds, 1 camera, 96, 128) RGBA bytes, on the device
Image.fromarray(rgb.numpy()[0, 0]).save("first.png")
```

## Where to go next

| you want to | read |
| --- | --- |
| render your own robot or scene | [Quickstart](docs/quickstart.md) |
| train a policy on images | [Robotics](docs/robotics.md) |
| give every world another look | [Randomisation](docs/domain_randomisation.md) |
| choose between speed and image quality | [Settings and presets](docs/settings.md) |
| see what raywarp can do | [Gallery](docs/gallery.md) |
| find anything else | [All pages](docs/README.md) |

What changed between versions is in the [changelog](CHANGELOG.md). To work on raywarp itself, read
[CONTRIBUTING.md](CONTRIBUTING.md).

## Citation

```bibtex
@software{raywarp,
  author = {Blanchon, Julien},
  title = {raywarp: batched physically based ray tracing for robot learning},
  url = {https://github.com/julien-blanchon/raywarp},
  version = {0.4.1},
  year = {2026},
}
```

## Licence and credits

Apache-2.0 ([LICENSE](LICENSE)). The wheels include the NVIDIA OptiX SDK headers and the NVIDIA MDL
SDK under their own licences.

raywarp builds on NVIDIA Warp, OptiX and the MDL SDK, [MuJoCo](https://github.com/google-deepmind/mujoco)
and [MuJoCo Warp](https://github.com/google-deepmind/mujoco_warp), [Newton](https://github.com/newton-physics/newton),
[OpenUSD](https://openusd.org) and [MaterialX](https://materialx.org). Its shading follows the
[OpenPBR](https://academysoftwarefoundation.github.io/OpenPBR/) specification and
[Filament](https://google.github.io/filament/Filament.html). Five fixes come from
[YanzuoLu's fork](https://github.com/YanzuoLu/raywarp). The scenes and models in the images are
credited in the [gallery](docs/gallery.md#credits).
