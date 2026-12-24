# Video and datasets

[Record a video](#record-a-video), [save images with their labels](#save-a-dataset), or
[go through many scenes](#render-many-scenes-quickly).

## Record a video

From the shell, the camera turns once around the scene:

```bash
raywarp record robot/scene.xml robot.mp4 --worlds 16 --size 1280x720
```

Several worlds are tiled in one picture. `raywarp record --help` lists the options, such as `--frames`, `--orbit`
(degrees) and `--settings fast`. Recording needs the `ffmpeg` command.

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

The recorder takes the default `rgb` output. With a captured graph, call `write` after `graph.launch`, never inside the
capture.

| option | default | meaning |
| --- | --- | --- |
| `layout` | `"streams"` | one file per world and camera; put `{world}` and `{cam}` in the file name. `"mosaic"` tiles all of them in one file. |
| `backend` | `"auto"` | `"nvenc"` encodes on the GPU and needs `raywarp[video]`, `"x264"` encodes on the CPU. `"auto"` uses the GPU if it can. |
| `codec` | `"h264"` | `"hevc"` allows larger pictures on the GPU: 8192 pixels per side, not 4096 |
| `bits_per_pixel` | 0.15 | quality; the bitrate is this times width, height and fps |
| `depth` | 6 | frames in flight before `write` waits |

| problem | cause and remedy |
| --- | --- |
| `rec.stats.backend` is `x264` | `rec.stats.reason` says why the GPU did not encode. A100 and H100 have no video encoder. |
| the picture is too large for the GPU's encoder | `"auto"` encodes it on the CPU, `"nvenc"` raises. A mosaic gets there quickly: 64 worlds of 1280 x 720 are 10240 pixels wide. Use `"hevc"`, smaller images or fewer worlds. |
| `rec.stats.blocked_s` is above zero | The encoder is slower than the renderer. Try `nvenc_preset="P1"`, a mosaic, or fewer worlds. |
| too many files at once on a GeForce card | The driver limits how many videos it encodes at a time. Use a mosaic. |
| `hevc` raises on the CPU | It cannot encode pictures 34 to 48 pixels wide. Use `"h264"`. |

## Save a dataset

Labels come from the same render as the image. This writes colour, depth, object ids and the camera matrix of two
scenes:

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

With `aa.mode="none"` every frame stands alone and one render is enough. For the other images, classes and boxes you can
save, see [outputs](cameras.md#outputs) and [labels](cameras.md#labels).

## Render many scenes quickly

A renderer belongs to one scene. For the next scene, close it and create another; nothing compiles again. To lose
little time between scenes:

- **USD:** convert the files once with `raywarp prepare`. Load the next `.rayw` in a thread while the current scene
  renders; `rw.Scene.load` does not touch the GPU.
- **MuJoCo:** save compiled models with `mujoco.mj_saveModel(model, "scene.mjb")`. They load faster than XML, but only
  with the same version of MuJoCo.
- **Memory:** `Renderer(output_arrays={"rgb": array})` makes every renderer write to the same array.

### Write files without waiting for the GPU

`.numpy()` makes the GPU and the loop wait for each other. To keep both busy, copy each image into pinned CPU memory
and let another thread write the files:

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
