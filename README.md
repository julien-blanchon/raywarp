# raywarp

raywarp renders many simulated worlds at once on one GPU. It is a physically based ray tracer for robot
learning, written in Python on [NVIDIA Warp](https://github.com/NVIDIA/warp) and OptiX. It reads
MuJoCo Warp, Newton and Isaac Lab simulations and USD, glTF and MJCF scenes, and writes images,
depth, segmentation and other labels into arrays on the GPU.

<p align="center"><img src="docs/images/atelier.webp" alt="A brick workshop in the evening sun with a robot arm on a table and a robot dog, rendered by raywarp" width="100%"></p>

## Install

```bash
pip install "raywarp[mujoco]"   # or [newton], [usd], [video], [all]; Python 3.12 or newer
raywarp warmup                  # once per machine: compiles the GPU programs
raywarp info                    # GPU, driver, and which ray tracer will be used
```

GPUs with RT cores need NVIDIA driver R580 or newer. Data-centre GPUs without RT cores and the CPU
use raywarp's own tracer. The [setup page](docs/install.md#the-one-time-setup) says what the warmup
covers and when to run it again.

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

`r.render(d).torch()` gives the same memory as torch tensors, without a copy.

## Documentation

- [Quickstart](docs/quickstart.md): a first render from MuJoCo, Newton, USD or glTF
- [Documentation index](docs/README.md): every page
- [Gallery](docs/gallery.md): the demo scripts and what they show
- [Contributing](CONTRIBUTING.md): the layout of the code, tests and benchmarks
- [Changelog](CHANGELOG.md)

## Citation

```bibtex
@software{raywarp,
  author = {Blanchon, Julien},
  title = {raywarp: batched physically based ray tracing for robot learning},
  url = {https://github.com/julien-blanchon/raywarp},
  version = {0.4.0},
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
