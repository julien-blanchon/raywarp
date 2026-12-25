# raywarp-live

One process keeps raywarp and one open scene. After an edit of the scene's files it renders again without a new start. The
image is the one a new process renders.
Proof of concept: it runs from a checkout of this repository and is not on PyPI.

```sh
cd live && uv sync                                       # Python 3.13, with the raywarp of this checkout
uv run raywarp-live start scene.usda --out live.png &    # holds the scene; --watch: renders at every save
uv run raywarp-live render                               # after an edit; needs no raywarp import
uv run raywarp-live render --camera=2,-2,1.5:0,0,0.5:45 --set gi.enabled=false
uv run raywarp-live stop
```

An answer is one JSON line:

```json
{"ok": true, "image": "live.png", "way": "moved", "why": "", "seconds": {"scene": 0.23, "image": 0.27, "total": 0.5}, "warnings": []}
```

In Python:

```python
from raywarp_live.session import Session

with Session("scene.usda") as session:
  session.render("before.png")
  ...  # edit scene.usda
  print(session.render("after.png"))
```

## What an edit costs

The cheapest way that gives the image of a new process is taken; `way` names it, `why` says what ruled the cheaper ones out.

| Edit of a USD scene | `way` |
| --- | --- |
| none | `unchanged` |
| camera, settings | `look` |
| move an object, a light or a camera | `moved` |
| a number of a light or a material (colour, roughness, intensity) | `moved` |
| a texture file | `textures` |
| a number that becomes zero or was zero; opacity; a new texture, material or light | `reload` |
| add, remove or reshape a mesh | `reload` |

glTF and MJCF scenes are read again after any edit of a file.

Seconds from the edit to the new exact image, against a new process that opens the edited scene (512x512, one RTX PRO 6000; both
with their programs compiled; one or two edits each):

| Edit | franka | new process | atelier | new process |
| --- | --- | --- | --- | --- |
| move an object | 0.5 to 0.6 | 5.6 to 5.8 | 0.9 | 7.7 |
| a material's value | 0.6 | 5.5 to 5.8 | 1.1 | 7.8 |
| add a mesh | 0.9 to 1.0 | 5.5 to 5.7 | 4.0 | 11.7 |
| reshape a mesh in a file below | 1.0 | 5.6 to 5.8 | 4.1 to 4.4 | 12.1 to 12.3 |

`reliability.edits time` measures both sides.

A full read takes longer with more meshes and MDL materials. An edit inside of one huge text file (`.usda`) also costs the
parse of that file. A feature the scene did not use before is compiled once, as in a new process (3 to 40 s).

## Is it reliable?

`reliability/` edits scenes as a user does and compares every image, and the one after the undo, with a new process: every
pixel must be the same, and nothing may compile. It moves objects and the camera, changes values of materials and lights, a texture,
the points of a mesh and files that the scene refers to, adds and removes meshes, and makes four mistakes (broken syntax, a
missing texture, a missing reference, half a file), which must give an error and keep the last good image.

```sh
uv run python -m reliability.edits check scenes.tsv --work /tmp/edits   # also: open, time, endure; then: table
```

A line of `scenes.tsv` is a name, `core` or `full`, a file and a view (or none), separated by tabs.

Two rounds so far, 512x512, one RTX PRO 6000:

| Round | Scenes | Edits of a scene | The new process | Result |
| --- | --- | --- | --- | --- |
| first | all 18 | 8 to 23, and the 4 mistakes | could reuse the indirect light the session had baked | every image the same |
| strict, just before 0.4.1 | 13 | 9 to 23, and the 4 mistakes | bakes its own; only compiled programs are shared | 9 scenes the same; in 4, up to 0.01 % of the pixels off by 1 of 255 |

The difference in the strict round comes from the bake, not from the session: 10 or 16 new processes of the same files differ
from each other by the same amount in those 4 scenes (apartment, mega_warehouse, morning_kitchen, titration_bench).

The strict round has not finished for the five largest scenes: bistro, lobby_city, old_attic, isaac_warehouse and isaac_hospital.

A long session: after 500 random edits of atelier (first round) every image was right and no file stayed open. Host memory moved
between 2.7 and 3.2 GB and ended at 2.9; GPU memory between 2.1 and 2.3 GB. Its edits took longer towards the end, on a machine that
was busier too. Counted on the CPU, reading, building and uploading take the same work after 500 edits (franka) and 400 (atelier) as
at the start; the GPU's part is not measured yet.

## Limits

- A new texture file in a scene whose MDL materials are baked from textures (old_attic) bakes them again: the slowest edit we know.
- Some material values of MDL scenes (isaac_hospital) read the whole scene; so does a move, a material or a light in a scene with
  point instancers (bistro).
- USD short cuts (`moved`, `textures`) hold for plain cases; else the whole file is read again and
  `why` says so.
- An object that changes its place and its material in the same save is read with the whole scene.
- A file with an error, or one saved while it is read, gives an error; the last good scene stays.
- After an error `--watch` follows the files of the last good scene; `render` always looks again.
- One scene per process (`--name` for several); a stage your own code holds open cannot be read.
- MJCF models are shown at their initial state.
- The first image after an edit, not a converged one: `render` starts a new renderer each time.
