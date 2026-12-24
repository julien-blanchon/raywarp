# Cameras, outputs and sensors

Choose what each camera sees and what the renderer writes: [cameras and lenses](#cameras),
[images and depth](#outputs), [labels, boxes and point clouds](#labels), [LiDAR](#lidar) and
[camera noise](#camera-and-depth-noise).

The examples share this small scene:

```python
import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco

mjm = mujoco.MjModel.from_xml_string("""
<mujoco><worldbody>
  <light pos="0.5 -0.5 2" dir="-0.2 0.2 -1"/>
  <geom name="table" type="box" size="1 1 0.02" pos="0 0 -0.02" rgba="0.6 0.4 0.2 1"/>
  <geom name="cube" type="box" size="0.08 0.08 0.08" pos="0.5 0.4 0.08" rgba="0.2 0.7 0.3 1"/>
  <body name="ball" pos="0 0 0.1"><freejoint/><geom name="ball" type="sphere" size="0.1" rgba="0.9 0.2 0.1 1"/></body>
  <camera name="front" pos="0 -1.6 1.4" xyaxes="1 0 0 0 0.66 0.75" fovy="45"/>
</worldbody></mujoco>""")
m = mjw.put_model(mjm)
d = mjw.make_data(mjm, nworld=2)
mjw.forward(m, d)
scene = rw.integrations.mujoco.scene(mjm, m)
fast = rw.RenderSettings().replace(rw.FAST)
```

## Cameras

Pass a list of cameras to the `Renderer`: names of cameras in the scene, or `rw.CameraSpec`s. `cameras=None` takes
every camera of the scene.

```python
cameras = [
  "front",  # the scene's camera: its lens and its pose
  rw.CameraSpec(mount="front", fovy=30.0, local=(np.array([0.1, 0.0, 0.0]), np.eye(3))),  # moves with "front"
  rw.CameraSpec(fovy=60.0),  # free: you set its pose
]
r = rw.Renderer(scene, nworld=2, cameras=cameras, resolution=(64, 48), settings=fast)
pose = wp.transformf((0.0, -3.0, 1.0), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 1.25))
r.camera_pose.fill_(pose)  # (worlds, cameras): used by the free ones; looks along -z, +y is up
r.set_clip(znear=0.05, camera=2)
r.render(d)
```

### Lenses

| lens | how to ask for it |
| --- | --- |
| pinhole | `CameraSpec(fovy=...)`, or `intrinsics=(fx, fy, cx, cy)` with `sensor_size=` |
| orthographic | `CameraSpec(projection="orthographic", fovy=height_in_metres)` |
| OpenCV with distortion | `CameraSpec.from_opencv(K, (width, height), distortion=(k1, k2, p1, p2, ...))`: 4, 5, 8 or 12 coefficients |
| fisheye | `CameraSpec(projection="fisheye", fovy=220.0)`, or `CameraSpec.from_opencv_fisheye(K, (width, height), (k1, k2, k3, k4))` |
| F-Theta | `CameraSpec(projection="ftheta", ...)` |
| Double Sphere | `CameraSpec(projection="double_sphere", distortion=(xi, alpha))` |
| your own rays | `CameraSpec(rays=array)`: an origin and a direction for each pixel, shape (height, width, 2, 3) |

- One renderer can mix lenses. Only cameras made of your own rays cannot be mixed with others.
- Fisheye depth is measured along the ray, not along the view axis.

### Different cameras in one renderer

| option of `CameraSpec` | effect |
| --- | --- |
| `outputs=("depth",)` | this camera writes only some of the outputs |
| `resolution=(width, height)` | this camera has its own size; the images are then in `out.cameras[i]` |
| `exposure=1.0` | this camera's image is brighter by one stop, which is twice as bright |

## Outputs

<p align="center"><img src="figures/outputs.svg" alt="One render call writes the requested images, each an array of shape worlds, cameras, height, width" width="100%"></p>

Ask for the images you need. By default that is only `rgb`. Name them with `rw.Outputs.of("rgb", "depth")`, or
give each one its options:

```python
outputs = rw.Outputs(
  rgb=rw.settings.ColorOutput(),
  depth=rw.settings.DepthOutput(miss="inf", dtype="float16"),
  seg=rw.settings.IdOutput(),
)
r = rw.Renderer(scene, nworld=2, cameras=["front"], resolution=(64, 48), settings=fast.replace(outputs=outputs))
out = r.render(d)
assert out.depth.shape == (2, 1, 48, 64) and out.normal is None  # not requested
```

| output | holds | options |
| --- | --- | --- |
| `rgb` | display colour, RGBA bytes | `ColorOutput(channels=3, planar=True, dtype="float16")` for a policy; `alpha=True` for coverage |
| `hdr` | linear radiance before exposure | |
| `luminance` | a grey image of the display colour | |
| `depth` | metres; 0 where nothing is hit | `DepthOutput(convention="radial", miss="inf")` |
| `seg` | which object: the geom, shape or instance; -1 where nothing is hit | |
| `semantic` | the class of the object, see [labels](#labels) | |
| `material` | material id | |
| `normal` | world-space normal | `NormalOutput(frame="geometric")`: without normal maps |
| `position`, `uv` | the world-space point, the texture coordinate | |
| `albedo`, `roughness`, `metallic`, `emission` | the surface as shaded | |
| `direct`, `indirect` | light straight from the lights, and from everything else | |
| `shadow` | how much of one light is visible | `ShadowOutput(light="sun")` |
| `motion` | how far the point moved since the last frame, in pixels | `MotionOutput(status=True)` adds `flow_status`: whether each vector is valid |

Good to know:

- **Memory:** `dtype="float16"` halves the size of a float output.
- **Speed:** without colour, light or material outputs, raywarp traces one ray per pixel and shades nothing. Depth and
  ids alone are much cheaper than colour.
- **Edges:** a pixel of `depth`, `seg` or another surface output describes one surface, the one under the centre of
  the pixel. It is never a mix of two.
- **`direct`, `indirect` and `shadow` beside a colour output:** with the temporal filter (`aa.mode="taa"`) they can lie up
  to half a pixel off the other outputs, and move every frame. If they have to line up, set `aa.mode="none"` or
  request them without colour.

<p align="center"><img src="images/outputs.webp" alt="Six outputs of one render" width="100%"></p>

One render, coloured for viewing. Above: `rgb`, `depth`, `seg`. Below: `normal`, `albedo`, `motion`, with the camera
moving sideways.

## Labels

`seg` tells objects apart. For classes, request `semantic` and say which objects belong to which class:

```python
r = rw.Renderer(
  scene,
  nworld=2,
  cameras=["front"],
  resolution=(64, 48),
  settings=fast.replace(outputs=rw.Outputs.of("rgb", "depth", "seg", "semantic")),
)
names = r.set_semantics({"ground": ["table"], "object": ["ball", "cube"]})  # name patterns
assert names == ("background", "unlabelled", "ground", "object")  # ids 0, 1, 2, 3
r.render(d)
```

`set_semantics(rules, worlds=...)` labels only some worlds. An id means the same class in all of them.

### Boxes, point clouds and camera matrices

These calls use the last render and leave their results on the device:

```python
boxes = r.bounding_boxes(d, source="seg", occlusion="projected_box")  # 2D and 3D boxes, occlusion, truncation
cloud = r.point_cloud(256, labels="seg", seed=0)  # 256 points per world, from all cameras; None: every pixel
info = r.camera_info()  # intrinsics, distortion and camera-to-world poses, in OpenCV axes
nocs = r.nocs(d)  # each pixel's place inside its own object, between 0 and 1
assert cloud.points.shape == (2, 256) and boxes.bbox_2d_tight.shape == (2, 1, len(boxes.object_ids))
```

| call | request these outputs | gives |
| --- | --- | --- |
| `bounding_boxes` | `depth`, `seg` or `semantic` | `bbox_2d_tight`, `bbox_2d_loose`, `obb_*` (world and camera frame), `occlusion`, `truncation`; `groups={"robot": ["link_*"]}` joins parts |
| `point_cloud` | `depth` | `points`, `count`, and `ids` with `labels=` |
| `camera_normals` | `normal` | normals in the frame of each camera |
| `nocs` | `depth`, `seg` | normalised object coordinates |

`occlusion="projected_box"` estimates how much of an object is hidden; `"exact"` traces each object alone, which is
slower. `bounding_boxes` and `point_cloud` take `out=` to write into the arrays of an earlier call. raywarp does not
write COCO, BOP or KITTI files.

## LiDAR

```python
pattern = rw.LidarPattern.grid(16, 4, v_fov_deg=(-20.0, 20.0))  # or .ouster_os1(), .velodyne_vlp16(), ...
lidar = rw.LidarSensor(scene, rw.LidarConfig(pattern=pattern, min_range=0.1, max_range=50.0), nworld=2)
lidar.pose.fill_(wp.transformf((0.0, -1.5, 0.5), wp.quat_from_axis_angle(wp.vec3(0.0, 0.0, 1.0), 1.57)))
scan = lidar.scan(d)
assert scan.points.shape == (2, 4, 16)  # worlds, beams, steps; x forward, y left, z up
lidar.close()
```

| part | choices |
| --- | --- |
| patterns | `ouster_os0`, `ouster_os1`, `velodyne_vlp16`, `hesai_xt32`, `livox_mid360`, or your own `grid` |
| what a scan holds | `ranges`, `hit_mask`, `points`, `intensity`; more with `LidarConfig(world_points=True, segmentation=True)` |
| motion | `LidarConfig(rolling_shutter=True)` distorts the scan by the motion of the sensor |
| noise | `LidarConfig(noise=rw.LidarNoise(...))` adds range noise and missing returns |

## Camera and depth noise

The `sensor` settings imitate a real camera. All are off by default. They change `rgb`, `luminance` and `depth`; the
other outputs stay clean.

```python
noisy = fast.replace(
  {
    "outputs": rw.Outputs.of("rgb", "depth", "motion"),
    "sensor.noise": True,  # shot noise and read noise
    "sensor.read_noise": 5.0,
    "sensor.vignette": (-0.3, 0.0, 0.0),
    "sensor.motion_blur": 0.3,  # share of the frame time; needs the motion output
    "sensor.depth": "stereo",  # errors of an active stereo camera
    "sensor.max_depth": 5.0,
  }
)
r = rw.Renderer(scene, nworld=2, cameras=["front"], resolution=(64, 48), settings=noisy)
r.render(d)
```

| effect | settings, all in `sensor` |
| --- | --- |
| noise that changes every frame | `noise`, `full_well`, `read_noise` |
| noise that is fixed per pixel | `prnu_sigma`, `dsnu_sigma` |
| colour filter, bit depth, compression | `bayer`, `bits`, `jpeg_quality` |
| lens | `vignette`, `aberration` |
| response curve | `response` |
| motion | `motion_blur`; `rolling_shutter`, exact with `ray_rolling_shutter=True` |
| depth from stereo | `depth="stereo"`, `baseline`, `disparity_noise`, `disparity_step` |
| depth from time of flight | `depth="range"`, `range_noise` |
| missing depth | `min_depth`, `max_depth`, `dropout`, `edge_dropout`, `edge_threshold` |

Each value is explained in the [table of all settings](settings.md#all-fields). Noise, vignette, response and
aberration can differ per world ([randomisation](domain_randomisation.md#what-can-vary)).
