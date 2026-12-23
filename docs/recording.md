# Video and datasets

## Record a video

From the shell, with the camera moving around the scene:

```bash
raywarp record robot/scene.xml robot.mp4 --worlds 16 --size 1280x720
```

Options: `--frames 150`, `--fps 30`, `--orbit 360` (degrees), `--settings fast`, `--codec hevc`,
`--backend nvenc`. Several worlds are tiled on one picture.

From Python, inside your own loop:

```python
# docs: skip (needs ffmpeg, and a renderer `r` with a simulation `d`)
from raywarp.video import recorder

nworld, ncam, height, width = r.outputs.rgb.shape
with recorder("run.mp4", (nworld, ncam, height, width), fps=30, layout="mosaic") as rec:
  for _ in range(300):
    mjw.step(m, d)
    r.render(d)
    rec.write(r.outputs.rgb)  # returns at once: other processes encode
print(rec.stats)  # which encoder was used, and how long `write` had to wait
```

| option | default | meaning |
| --- | --- | --- |
| `layout` | `"streams"` | one file per world and camera; put `{world}` and `{cam}` in the name. `"mosaic"` tiles all of them in one file. |
| `backend` | `"auto"` | `"nvenc"` encodes on the GPU (needs `raywarp[video]`), `"x264"` on the CPU. `auto` takes NVENC if it can and says why not in `rec.stats.reason`. |
| `codec` | `"h264"` | NVENC writes H.264 up to 4096 pixels per side; `"hevc"` goes up to 8192 |
| `bits_per_pixel` | 0.15 | quality; the bitrate is this times width, height and fps |
| `depth` | 6 | frames in flight before `write` waits |

- The recorder needs the default `rgb` output, and the `ffmpeg` command.
- With a captured graph, call `write` after `graph.launch`, never inside the capture.
- A picture larger than NVENC allows is encoded on the CPU with `auto`, and raises with `backend="nvenc"`. A
  mosaic of many worlds gets there quickly: 64 worlds of 1280 x 720 are 10240 pixels wide.
- HEVC on the CPU cannot encode frames 34 to 48 pixels wide, and raises. Use `h264` for those.
- A100 and H100 have no video encoder, so there `auto` uses the CPU.
- GeForce drivers limit how many files can be encoded at once. Use a mosaic if you hit the limit.
- If `rec.stats.blocked_s` is above zero, the encoder is slower than the renderer. Try
  `nvenc_preset="P1"`, a mosaic, or fewer worlds.

## Save a dataset

Labels come from the same render as the image ([outputs](cameras.md#outputs), [labels](cameras.md#labels)):

```python
import numpy as np

import raywarp as rw


def room(color: tuple[float, float, float]) -> rw.Scene:
  """Stands for your own scenes: rw.Scene.load("scene.rayw"), rw.formats.usd.load(path), ..."""
  b = rw.SceneBuilder()
  paint = b.add_material(rw.Material(base_color=color))
  b.add_instance("box", material=paint, size=(2.0, 0.05, 1.2), xform=np.c_[np.eye(3), [0.0, 2.0, 1.2]])
  b.add_light(rw.Light.point((0.0, 0.0, 2.2), intensity=80.0))
  return b.build()


settings = rw.RenderSettings().replace(rw.QUALITY).replace(outputs=rw.Outputs.of("rgb", "depth", "seg"))
pose = np.array([0.0, -1.9, 1.3, 0.707, 0.0, 0.0, 0.707], np.float32)  # position, then quaternion x y z w
for i, host in enumerate([room((0.8, 0.2, 0.2)), room((0.2, 0.4, 0.8))]):
  with rw.Renderer(rw.upload(host), nworld=2, cameras=[rw.CameraSpec(fovy=70.0)], resolution=(32, 24), settings=settings) as r:
    r.camera_pose.assign(np.tile(pose, (2, 1, 1)))
    for _ in range(4):
      out = r.render()  # a few frames, for the temporal filter to settle
    cameras = r.camera_info()
    np.savez(f"scene{i}.npz", rgb=out.rgb.numpy()[..., :3], depth=out.depth.numpy(), seg=out.seg.numpy(), k=cameras.k.numpy())
```

With `aa.mode="none"` every frame stands alone and one render is enough.

## Many scenes, quickly

A renderer belongs to one scene. For the next scene, close it and create another; the compiled
programs are shared.

- Convert USD files once with `raywarp prepare`, and load the next `.rayw` in a thread while the
  current scene renders. `rw.Scene.load` does not touch the GPU.
- Save compiled MuJoCo models with `mujoco.mj_saveModel(model, "scene.mjb")`. They load faster than
  XML. The file only works with the same version of MuJoCo.
- `Renderer(output_arrays={"rgb": array})` makes every renderer write to the same memory.
- `.numpy()` makes the GPU and the loop wait for each other. To keep both busy, copy into pinned memory and let another thread write the files:

```python
# docs: skip (needs a GPU, a renderer `r`, a simulation `sim` and STEPS)
import queue
import threading

import warp as wp

slots = [wp.empty(r.outputs.rgb.shape, dtype=wp.vec4ub, device="cpu", pinned=True) for _ in range(4)]
free, full = queue.Queue(), queue.Queue()
for i in range(len(slots)):
  free.put(i)


def save() -> None:
  while (item := full.get()) is not None:
    i, copied, path = item
    wp.synchronize_event(copied)  # wait for this copy only
    np.save(path, slots[i].numpy()[..., :3])
    free.put(i)


thread = threading.Thread(target=save)
thread.start()
for t in range(STEPS):
  r.render(sim)
  i = free.get()  # waits only if every slot is still being written
  wp.copy(slots[i], r.outputs.rgb)
  full.put((i, wp.record_event(), f"rgb_{t:06d}.npy"))
full.put(None)
thread.join()
```
