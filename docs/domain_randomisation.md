# Randomisation

Give each world its own colours, lights, textures, objects and camera:

1. **Declare** what varies when you create the renderer.
2. **Write** the tables, on the device, between frames. Row `w` belongs to world `w`.
3. **Render** as usual. Nothing compiles, and captured graphs keep working.

If you use [MuJoCo Warp](#mujoco-warp) or [mjlab](#mjlab), you often need no declaration: raywarp reads the per-world
arrays of the model.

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

| in `rw.PerWorld` | names |
| --- | --- |
| `material=[...]`, values | `base_color`, `base_metalness`, `base_diffuse_roughness`, `specular_roughness`, `specular_weight`, `specular_ior`, `coat_weight`, `coat_roughness`, `coat_ior`, `emission_luminance`, `alpha_cutoff` |
| `material=[...]`, textures | `texture` (which one), `tex_variation` (offset, rotation, hue), `tex_affine` (contrast), `tex_repeat` |
| `material=[...]`, per object | `color` (a tint), `instance.material` (which material) |
| `light=[...]` | `active`, `strength`, `color`, `pos`, `dir`, `radius`, `cast_shadow`, `type` |
| `env=[...]` | `id` (which sky), `yaw`, `intensity`, `exposure`, `ambient`, `fog.color`, `fog.range`, `grading.*`, `sensor.noise`, `sensor.vignette`, `sensor.response`, `sensor.aberration` |
| `camera=[...]` | `fovy`, `intrinsics`, `distortion` |
| `visible=[patterns]` | whether an object is shown |
| `pose=`, `size=`, `mesh=` `[patterns]` | where a fixed object is, how big it is, which mesh it has |

A pattern such as `"distractor_*"` matches geom names, shape labels or prim paths. One that matches nothing is an
error. `print(r.per_world)` lists the tables with their names and shapes.

These are always per world, without a declaration: the state of the simulator, the poses of free cameras
(`r.camera_pose`), decals (`r.set_decals`) and colour tables (`r.set_lut`).

## How to vary common things

| you want | do this |
| --- | --- |
| another number of lights or objects per world | Put all of them in the scene. Switch lights with `light=["active"]` and objects with `visible=`. |
| to hide an object | Use `visible`, not a transparent colour. |
| glass in some worlds, a solid in others | Place both objects and switch with `visible`. A material is glass in every world or in none. |
| another opacity | `PerWorld(alpha=True)` lets the alpha of a declared colour vary. Shadows keep the opacity of the scene. |
| random texture offsets, rotations, hues, contrast | `rw.randomize.jitter` and `rw.randomize.contrast` draw the values for `tex_variation` and `tex_affine`. |
| another sky | Load several, `rw.Lighting(envmap=[a, b, c])`, and write `env.id`. `rw.scene.sun_sky(elevation, azimuth)` makes a clear sky. |
| another brightness of the sky | Write `env.intensity`. It scales the sky of the scene; if that has intensity 0, it is the intensity itself. |

- Declare only what varies. A value that is not declared is shared by every world.
- `pose`, `size` and `mesh` cost memory: each world gets its own copy of those objects. The other fields do not copy
  geometry.
- Call `r.reset_worlds(ids)` for the worlds you changed, so that no trace of the old look stays in the image.

## MuJoCo Warp

raywarp reads the arrays of the model on every render. Give an array one row per world, and each world shows its own
values. No declaration is needed:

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

| arrays of `m` | how to use them |
| --- | --- |
| `geom_rgba`, `geom_matid`, `geom_size`, `geom_dataid`, `mat_rgba`, `mat_emission`, `mat_specular`, `mat_texid`, `mat_texrepeat`, `light_active`, `light_diffuse`, `light_type`, `light_castshadow`, `light_cutoff`, `cam_fovy`, `cam_intrinsic` | write them; the next frame shows the change |
| `light_pos`, `light_dir`, `cam_pos`, `cam_quat` | write them, then call `mjw.forward` |

For anything else, declare the field in `PerWorld`. If a field is in both, the declared table wins.

## mjlab

mjlab's randomisation events write the same arrays, so they work without a change.

- **Random light intensity:** automatic exposure is measured per environment and evens it out. To see the difference,
  pass `settings=rw.RenderSettings().replace({"exposure.mode": "manual"})` to the camera sensor.
- **Anything else:** give the sensor a `per_world=` and write `env.scene["front"].renderer.per_world[...]`. The renderer
  exists once `data` has been read.

## Newton and Isaac Lab

- **Newton:** shapes whose `model.shape_color` differs between worlds when the scene is made show their own colour. To
  change colours later, declare `material=["color"]` and write `r.per_world["instance.color"]`. Move shapes through
  the model, not with `pose=`.
- **Isaac Lab:** what its events can change is listed in [robotics](robotics.md#isaac-lab).

## Indirect light

Indirect light is the light that bounces off walls and objects. raywarp computes ("bakes") it once from the fixed
scenery and stores it. It follows the lights and materials of each world:

| you change | work for raywarp |
| --- | --- |
| robots, moved objects, cameras, exposure | none: only fixed scenery gives indirect light |
| the colour or strength of a light, a light on or off, the brightness of the sky | very little: stored light is recombined |
| materials, another sky or its rotation, a light that moved | rays are traced again for the worlds that changed |
| a value that all worlds share | everything is baked again. Declare it per world instead. |

To keep this cheap:

- **Update once per episode:** set `gi.relight="on_request"` and call `r.request_gi_relight(mask)` at the reset.
- **Lights that move all the time,** such as one on a robot: list them in `PerWorld(dynamic_lights=[0])`. They then give
  direct light only.

<details><summary>Special cases: many lights, lights that start switched off, comparing worlds exactly</summary>

| case | what happens | what to do |
| --- | --- | --- |
| more than 16 lights and `light=["pos"]`, `"dir"` or `"type"` | raywarp no longer stores which lights each place can see, and warns. Far lights can shine through walls. | List the lights that move in `dynamic_lights` too. |
| a light with intensity 0 in the scene file, turned on per world | Its light bounces only twice, so a closed room gets too little indirect light. | Give it its usual intensity in the file and turn it off per world. |
| a simulator moves a light that stood still until then | Its indirect light can keep the old shadows for one frame. | |
| worlds that were all equal get their first own materials | One frame can still show the earlier indirect light. | Call `r.reset_worlds()`. |
| at most half of the worlds look different from each other | Each distinct look gets its own exact bake. With more, all share one bake that is adjusted per world. So a world can differ slightly between such batches, or from its image rendered alone. | |
| worlds with different cut-outs (`alpha_cutoff`, an opacity map), when more than half of the worlds look different | The shared bake holds the holes of the scene file. A world whose leaves are nearly empty then keeps the light the full leaves reflect: up to 1.6 times too much on such leaves. | Vary the cut-out in few distinct steps, so that each look gets its own bake, or put the typical cut-out in the file. |
| a simulator fills a per-world array from the start | The scene has no value of its own, so the first bake uses the values of world 0. | |

</details>
