# How it works

What happens between a simulation state and an image, for readers who want to understand or change raywarp.
You do not need this page to use it.

## The parts

<p align="center"><img src="figures/architecture.svg" alt="Sources become a host scene, then a GPU scene; one renderer runs over two ray tracers and writes arrays on the device" width="100%"></p>

- An **adapter** reads one kind of source. It converts units, axes and materials, and says where the poses
  are in the simulator's state.
- A **`Scene`** describes the world in NumPy arrays, whatever it was loaded from. It can be saved as a `.rayw`
  file. MuJoCo Warp skips this step, because its model already is on the device.
- A **`GpuScene`** is the uploaded scene. Several renderers can share it.
- A **`Renderer`** draws a fixed number of worlds and cameras of one `GpuScene`. It holds the outputs, the
  per-world tables and what is remembered between frames.
- A **tracer** answers one question: what does this ray hit? There are two, OptiX and raywarp's own software
  tracer. Both run the same **pixel programs**: the code that follows a camera ray, lights what it hits and adds
  the reflection.

## Worlds share what they can

Most of a scene is the same in every world: the room, the table, the shelves. raywarp stores those
objects once. Each world has its own copy only of what moves in the simulation or was declared in
[`rw.PerWorld(pose=...)`](domain_randomisation.md#what-can-vary). A ray is traced against both parts and keeps
the nearer hit.

So shared scenery has to stay still. raywarp raises if a shared object moves, even by the same amount in every
world.

## One frame

<p align="center"><img src="figures/frame.svg" alt="The eleven steps of a frame, from reading the simulator's state to writing the outputs" width="100%"></p>

1. **Read the state.** The arrays of the simulator are used where they are.
2. **Pose the cameras.** The last poses are kept, to know how each point moved.
3. **Update the trees.** Rays are traced against a tree of boxes. For moving objects only the boxes are
   adjusted; now and then the tree is built anew.
4. **Indirect light.** A grid of probes in the fixed scenery stores the light that arrives from all sides. It is
   made on the first render and read afterwards. When the lights or materials of a world change, only that world is
   updated ([what costs what](domain_randomisation.md#indirect-light)).
5. **Camera rays.** One ray per pixel by default. It continues through glass and cut-outs.
6. **Light each hit.** Each point picks the lights that matter most to it and traces shadow rays to them. The
   other lights are estimated, and the indirect light is added.
7. **Reflections.** Each smooth surface sends one more ray.
8. **Temporal filter.** The new image is blended with the earlier ones, moved to where each surface is now. If a
   smaller image was traced, this step builds the full-size one.
9. **Display.** Contact shadows, bloom, exposure and tone mapping. Contact shadows darken the indirect light close
   to moving objects, which the probes do not see.
10. **Exact labels.** The temporal filter shifts the camera rays by less than a pixel each frame. Depth and labels
    must not jitter, so they get their own ray through the centre of the pixel.
11. **Sensor effects,** if any are on.

Steps that a setting turns off do not run. If you ask for depth or labels only, steps 6 to 9 do not
run either.

## Compiled once

raywarp's GPU programs are Python functions that Warp compiles. The scene, the settings and the number of worlds
are values that a program reads, not part of its code. So there is a fixed list of programs, and
[`raywarp warmup`](install.md#the-one-time-setup) can compile all of it ahead of time.

The pixel programs for OptiX are on the list in many versions, each without the code of some features. A scene runs the
smallest version that has everything it uses: one without glass skips the glass code. The last version has
everything, so every scene finds one.

Each compiled program is stored under a hash of its code. After an edit or an update, only the programs whose code
changed are compiled again.

## From the third frame on

On a GPU, the first frame prepares everything, the second is recorded as a CUDA graph, and later ones replay it.
Python then only starts the replay. `Renderer.capture` puts the simulation step and the policy in the same graph
([robotics](robotics.md#physics-and-rendering-in-one-graph)).

## What raywarp is not

It is not a path tracer. A path tracer averages many random rays per pixel. raywarp traces few and
approximates the rest: probes for indirect light, one ray for reflections, straight shadow rays through glass.
That makes it fast enough for training. When you need physical ground truth, render the same scene with a path
tracer.

To change the code, continue with [CONTRIBUTING.md](../CONTRIBUTING.md).
