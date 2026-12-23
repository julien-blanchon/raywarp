# Randomisation

Each world can have its own colours, lights, textures, objects and camera. You declare what varies
when you create the renderer, then write tables on the device between frames. Writing a table
compiles nothing, and captured graphs keep working.

<p align="center"><img src="figures/randomisation.svg" alt="Declare the fields that vary, write the tables, render: world w reads row w of every table" width="100%"></p>

```python
import numpy as np
import warp as wp

import raywarp as rw

NWORLD = 4
b = rw.SceneBuilder()
grey = b.add_material(rw.Material(base_color=(0.8, 0.8, 0.8), specular_roughness=0.9))
b.add_instance("box", material=grey, size=(2.0, 0.05, 1.2), xform=np.c_[np.eye(3), [0.0, 2.0, 1.2]], path="wall")
b.add_instance("box", material=grey, size=(0.3, 0.3, 0.3), xform=np.c_[np.eye(3), [0.3, 0.5, 0.3]], path="crate")
b.add_light(rw.Light.point((0.0, 0.0, 2.2), intensity=80.0, radius=0.05))
b.add_light(rw.Light.point((1.2, 1.2, 1.5), intensity=40.0, radius=0.05))

r = rw.Renderer(
  rw.upload(b.build()),
  nworld=NWORLD,
  cameras=[rw.CameraSpec(fovy=70.0)],
  resolution=(32, 24),
  settings=rw.RenderSettings().replace(rw.FAST),
  per_world=rw.PerWorld(  # 1. declare
    material=["base_color", "specular_roughness"],
    light=["active", "strength", "color"],
    env=["exposure"],
    camera=["fovy"],
    pose=["crate"],
    visible=["crate"],
  ),
)
home = np.array([0.0, -1.9, 1.3, 0.707, 0.0, 0.0, 0.707], np.float32)  # position, then quaternion x y z w
r.camera_pose.assign(np.tile(home, (NWORLD, 1, 1)))

rng = np.random.default_rng(0)
color = r.per_world["material.base_color"]  # 2. write; shape (worlds, materials), RGBA
tint = color.numpy()
tint[..., :3] = rng.uniform(0.1, 1.0, tint[..., :3].shape)
color.assign(tint)
strength = r.per_world["light.strength"]  # (worlds, lights)
strength.assign(strength.numpy() * rng.uniform(0.5, 1.5, strength.shape).astype(np.float32))
crate = r.per_world.columns("instance.pos", "crate")  # the columns of the objects named "crate"
crate.assign(crate.numpy() + rng.uniform(-0.3, 0.3, (NWORLD, 1, 3)).astype(np.float32))

rgb = r.render().rgb  # 3. render
```

In a training loop, write from the device and avoid the copy: `table.assign(warp_array)`, or
`wp.to_torch(table).uniform_(0.1, 1.0)`.

## What can vary

| declare | names |
| --- | --- |
| `material=[...]` | `base_color`, `base_metalness`, `specular_roughness`, `specular_weight`, `specular_ior`, `coat_weight`, `coat_roughness`, `emission_luminance` |
| textures, also in `material=` | `texture` (which one), `tex_variation` (offset, rotation, hue), `tex_affine` (contrast), `tex_repeat` |
| objects, also in `material=` | `color` (a tint per object), `instance.material` (which material) |
| `light=[...]` | `active`, `strength`, `color`, `pos`, `dir`, `radius`, `cast_shadow`, `type` |
| `env=[...]` | `id` (which sky), `yaw`, `intensity`, `exposure`, `fog.color`, `fog.range`, `grading.*`, `sensor.noise`, `sensor.vignette`, `sensor.response`, `sensor.aberration` |
| `camera=[...]` | `fovy`, `intrinsics`, `distortion` |
| `visible=[patterns]` | whether an object is shown: `instance.visible` |
| `pose=`, `size=`, `mesh=` `[patterns]` | where a fixed object is, how big, and which mesh it has |

Patterns such as `"distractor_*"` match geom names, shape labels or prim paths. A pattern that matches nothing
is an error.

Not declared, because they are always per world: the state of the simulator, the poses of free
cameras (`r.camera_pose`), decals (`r.set_decals`) and colour tables (`r.set_lut`).

## Rules

- **Declare only what varies.** A value that is not declared is shared, and changing it changes every world.
- **Number of lights or objects:** put all of them in the scene, then switch them with `light=["active"]` and `visible=`.
  To hide an object, use `visible`, not a transparent colour.
- **Colours change RGB only.** With `PerWorld(alpha=True)` the opacity varies too, but shadows
  keep the opacity of the scene.
- **Glass is the same in every world.** You cannot give one world a see-through material where the others have a
  solid one. Place both objects and switch with `visible`.
- **`pose`, `size` and `mesh` cost memory:** each world gets its own copy of those objects. The other fields share the
  geometry.
- **On a reset,** call `r.reset_worlds(ids)` for the worlds you changed.

Texture changes have helpers that draw random values: `rw.randomize.jitter` and `rw.randomize.contrast`. For different skies, load several
(`rw.Lighting(envmap=[a, b, c])`) and write `env.id`; `rw.scene.sun_sky(elevation, azimuth)` makes a
clear sky. `env.intensity` scales the sky of the scene. If the scene's sky has intensity 0, it is the intensity itself.

## Indirect light

The indirect light of each world follows its own lights and materials.

| change | work |
| --- | --- |
| a light's colour, strength or on/off; the brightness of the sky | no rays: recombined from what was baked |
| materials, another sky or its rotation, a light that moved | rays are traced again for the worlds that changed |
| robots, moved objects, cameras, exposure | none: only fixed scenery is baked |
| a value shared by every world | everything is baked again; declare it per world instead |

- To update once per episode rather than on every change, set `gi.relight="on_request"` and call
  `r.request_gi_relight(mask)` at the reset.
- Declare lights that move all the time, such as a lamp on a robot:
  `PerWorld(dynamic_lights=[0])`. They then give direct light only.
- From 17 lights on, raywarp stores which lights each place can see. `light=["pos"]` turns this off, with a
  warning: far lamps then shine through walls, and a hall gets 3 to 7 % brighter. To keep it, list the lamps that move in
  `dynamic_lights=[...]` instead; those give no indirect light.
- If a lamp is off in the scene file, give it its usual intensity there and turn it off per world. A lamp turned on
  from 0 also works, but its light bounces only twice, and a closed room gets a quarter to a half less indirect light.
- When worlds that were all equal get their first own materials, one frame can still show the earlier indirect light.
  With TAA it fades over the next frames. Call `r.reset_worlds()` with that first change to avoid it.
- When you move a simulator's lamp that stood still until then in some worlds, its indirect light can keep the old shadows
  for that one frame. A lamp that you move often is better declared: `PerWorld(dynamic_lights=[...])`, direct light only.
- The first bake of a scene is stored on disk and used again.

A world gives the same image alone, at any place in a batch, and after a reset. There are two exceptions:

- When at most half of the worlds are distinct, each distinct one gets an exact bake. Such a batch can differ
  slightly from its worlds rendered alone: in a small room by 2 % for light colours, and by 4 % for moved lights
  and wall colours.
- When a simulator fills a per-world table from the start, the scene has no value of its own, and the
  first bake uses world 0's.

## MuJoCo Warp and mjlab

raywarp reads the model's arrays, so batching an array is enough. No declaration is needed:

```python
import mujoco
import mujoco_warp as mjw

import raywarp.integrations.mujoco

mjm = mujoco.MjModel.from_xml_string("""
<mujoco><worldbody>
  <light pos="0.5 -0.5 2" dir="-0.2 0.2 -1"/>
  <geom name="table" type="box" size="0.6 0.4 0.02" pos="0 0 0.5"/>
  <geom name="ball" type="sphere" size="0.05" pos="0.2 0.2 0.57" rgba="0.9 0.9 0.1 1"/>
  <camera name="cam" pos="0 -1.0 1.1" xyaxes="1 0 0 0 0.6 0.8" fovy="50"/>
</worldbody></mujoco>""")
m = mjw.put_model(mjm)
m.geom_rgba = wp.array(np.repeat(m.geom_rgba.numpy()[:1], NWORLD, axis=0), dtype=wp.vec4)  # one row per world
d = mjw.make_data(mjm, nworld=NWORLD)
mjw.forward(m, d)
scene = rw.integrations.mujoco.scene(mjm, m, d)
mj = rw.Renderer(scene, nworld=NWORLD, cameras=["cam"], resolution=(32, 24), settings=r.settings)
rgba = m.geom_rgba.numpy()
rgba[:, mjm.geom("ball").id, :3] = rng.uniform(0.1, 1.0, (NWORLD, 3))
m.geom_rgba.assign(rgba)
rgb = mj.render(d).rgb
```

This works for `geom_rgba`, `geom_matid`, `geom_size`, `geom_dataid`, `mat_rgba`, `mat_emission`,
`mat_specular`, `mat_texid`, `mat_texrepeat`, `light_active`, `light_diffuse`, `light_type`,
`light_castshadow`, `light_cutoff`, `cam_fovy` and `cam_intrinsic`. Move lights and
cameras through `light_pos`, `light_dir`, `cam_pos` and `cam_quat`, then `mjw.forward`.

**mjlab.** Its randomisation events write these same arrays and need no change. Automatic exposure is
measured per environment, so it evens out a random light intensity. To keep the difference, pass
`settings=rw.RenderSettings().replace({"exposure.mode": "manual"})` to the camera sensor. For anything else, give the sensor a
`per_world=` and write `env.scene["front"].renderer.per_world[...]`. The renderer exists once `data` has been read.

If you declare a field in `PerWorld` as well, the declared table wins.

## Newton and Isaac Lab

- **Newton:** shapes whose `model.shape_color` differs between worlds show their own colour. For the rest, declare
  `material=["color"]` and write `r.per_world["instance.color"]`. A `shape_color`
  written later for such a shape is not read. Move shapes through the model, not with `pose=`.
- **Isaac Lab:** see what its events can change in [robotics](robotics.md#isaac-lab).
