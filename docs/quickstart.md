# Quickstart

Every example has the same three steps: turn a simulation or a file into a scene, create a
`Renderer`, call `render`. They run on the CPU as well as on a GPU.

## MuJoCo Warp

```python
import mujoco
import mujoco_warp as mjw

import raywarp as rw
import raywarp.integrations.mujoco

mjm = mujoco.MjModel.from_xml_string("""
<mujoco><worldbody>
  <light type="directional" dir="0.3 0.2 -1" castshadow="true"/>
  <geom type="plane" size="3 3 0.1" rgba="0.7 0.7 0.7 1"/>
  <body name="ball" pos="0 0 0.4"><freejoint/><geom name="ball" type="sphere" size="0.2" rgba="0.8 0.3 0.2 1"/></body>
  <geom name="crate" type="box" pos="0.6 0.2 0.2" size="0.2 0.2 0.2" rgba="0.2 0.4 0.9 1"/>
  <camera name="front" pos="0 -2.5 1.2" xyaxes="1 0 0 0 0.45 0.9" fovy="50"/>
  <camera name="side" pos="2 0 1" xyaxes="0 1 0 -0.4 0 0.9" fovy="60"/>
</worldbody></mujoco>""")  # or mujoco.MjModel.from_xml_path("robot.xml")
m = mjw.put_model(mjm)
d = mjw.make_data(mjm, nworld=8)

r = rw.Renderer(
  rw.integrations.mujoco.scene(mjm, m),
  nworld=8,
  cameras=["front", "side"],  # names in the model
  resolution=(64, 48),  # width, height
  settings=rw.RenderSettings(outputs=rw.Outputs.of("rgb", "depth", "seg")),
)
for _ in range(3):
  mjw.step(m, d)
  out = r.render(d)
assert out.rgb.shape == (8, 2, 48, 64)  # worlds, cameras, height, width; RGBA bytes
depth = out.depth.numpy()  # metres along the view axis, 0 where nothing is hit
seg = out.seg.numpy()  # geom ids, -1 where nothing is hit
```

- `render` returns arrays on the device. They are the same arrays every frame, overwritten in place.
- `.numpy()` waits for the GPU and copies to the host. For training, use `out.torch()`, which copies
  nothing ([robotics](robotics.md#observations-in-torch)).
- raywarp reads MuJoCo Warp's arrays in place. A change to `m.geom_rgba` shows in the next frame.

## Newton

```python
import newton
import newton.examples
import warp as wp

import raywarp as rw
import raywarp.integrations.newton

robot = newton.ModelBuilder()
robot.add_usd(newton.examples.get_asset("ant.usda"))
builder = newton.ModelBuilder()
builder.add_ground_plane()
builder.replicate(robot, 4)  # 4 worlds
model = builder.finalize()
state = model.state()

scene = rw.integrations.newton.scene(model, lighting=rw.Lighting.studio())  # Newton models have no lights
r = rw.Renderer(scene, nworld=model.world_count, cameras=[rw.CameraSpec(fovy=60)], resolution=(64, 48))
eye = wp.transformf((0.0, -3.0, 1.2), wp.quat_from_axis_angle(wp.vec3(1.0, 0.0, 0.0), 1.35))
r.camera_pose.fill_(eye)  # one pose per world and camera; the camera looks along its -z, +y is up
rgb = r.render(state).rgb
```

To keep the materials of the USD file, and Newton's own camera API, see
[robotics](robotics.md#newton).

## A USD or glTF file

```python
from pathlib import Path

import raywarp as rw
import raywarp.formats.usd

Path("demo.usda").write_text("""#usda 1.0
( upAxis = "Z"
  metersPerUnit = 1 )
def Sphere "ball"
{
  double radius = 0.3
  color3f[] primvars:displayColor = [(0.8, 0.3, 0.2)]
}
def Camera "camera"
{
  double3 xformOp:translate = (0, -3, 0)
  float3 xformOp:rotateXYZ = (90, 0, 0)
  uniform token[] xformOpOrder = ["xformOp:translate", "xformOp:rotateXYZ"]
}
""")
scene = rw.formats.usd.scene("demo.usda", lighting=rw.Lighting.studio())  # this file has no lights
print(scene.report)  # what was read, and what could not be
r = rw.Renderer(scene, nworld=1, cameras=None, resolution=(64, 48))  # None: the cameras of the file
rgb = r.render().rgb  # no simulation: nothing to pass
```

`rw.formats.gltf.scene("model.glb")` does the same for glTF (`import raywarp.formats.gltf`). The
converted scene is kept in the cache, so the second load is quick.

## Try another preset

```python
r.update_settings(rw.FAST)  # fewer effects, for training
r.render()
r.update_settings(rw.BALANCED)  # the default
```

[Settings and presets](settings.md) explains the difference.

## Next

If the image is black, dark or not what you expect, see [troubleshooting](faq.md). Otherwise, the
[documentation index](README.md) lists the pages by topic.
