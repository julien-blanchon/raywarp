"""`python -m reliability.plan LIST NAME FOLDER KINDS`: chooses the edits of a scene, in a process of its own.

FOLDER/new is the copy of the scene the edits are tried in; FOLDER/plan.json and FOLDER/edits are the result."""

from __future__ import annotations

import itertools
import json
import sys
from pathlib import Path

import numpy as np
import warp as wp
from raywarp.cache.paths import cache_dir

from reliability import plan_other, plan_usd, sight
from reliability.files import Camera, Edit, Mirror, Plan, entries


def main(listing: str, name: str, folder: str, kinds: str) -> None:
  """Writes the plan of scene `name`."""
  entry = entries(Path(listing), [name])[0]
  mirror = Mirror(Path(folder) / "new")
  store = Path(folder) / "edits"
  store.mkdir(parents=True, exist_ok=True)
  view = entry.view
  suffix = entry.path.suffix.lower()
  turn = np.eye(4)
  if suffix == ".xml":
    root = plan_other.write_root(mirror, entry.path)
    planner = plan_other.Mjcf(mirror, root, _mjcf(mirror.of(root), view), store)
  elif suffix in (".gltf", ".glb"):
    import raywarp.formats.gltf
    from raywarp.core.pipeline.upload.build import upload

    root = entry.path.with_name("live" + suffix)
    mirror.save(root, plan_other.lit(entry.path.read_bytes()))
    if suffix == ".gltf":
      mirror.own(entry.path)
    host = raywarp.formats.gltf.load(mirror.of(root), cache=None)
    turn[:3, :3] = [[1, 0, 0], [0, 0, -1], [0, 1, 0]]  # Y up
    seen = sight.look(upload(host), None, view, host, _names(host), turn, sight.framed(host))
    planner = plan_other.Gltf(mirror, root, seen, store)
  else:
    import raywarp.formats.usd
    from pxr import Usd
    from raywarp.core.pipeline.upload.build import upload
    from raywarp.formats.usd.stage.reader import stage_root

    root = plan_usd.write_root(mirror, entry.path)
    host = raywarp.formats.usd.read(mirror.of(root), mdl_cache=cache_dir()).build()
    turn = np.array(stage_root(Usd.Stage.Open(str(mirror.of(root)))))
    seen = sight.look(upload(host), None, view, host, _names(host), turn, sight.framed(host))
    planner = plan_usd.Planner(mirror, root, seen, store)
  makers = {
    "move": planner.moves,
    "camera": planner.cameras,
    "material": planner.materials,
    "texture": planner.textures,
    "add": lambda: iter([planner.added()]),
    "delete": planner.deletes,
    "light": planner.lights,
    "lower move": planner.moves_below,
    "lower points": planner.shapes,
  }
  edits: list[Edit] = []
  for kind in kinds.split(","):
    if kind == "mistakes":
      edits += planner.mistakes(entry.path)
    elif kind == "values":
      edits += planner.values() if isinstance(planner, plan_usd.Planner) else []
    else:
      edits += itertools.islice(makers[kind](), plan_usd.TRIES)
  Plan(str(root), planner.sight.camera, edits).save(Path(folder) / "plan.json")
  print(
    json.dumps({"root": str(root), "camera": planner.sight.camera, "edits": len(edits), "seen": len(planner.sight.objects)})
  )


def _names(host: object) -> list[str]:
  """The prim path of each segment id."""
  table = host.instances  # pyrefly: ignore[missing-attribute]  # a raywarp Scene
  paths = table.paths.tolist()
  names = [""] * (int(table.segment.max(initial=-1)) + 1)
  for segment, prim in zip(table.segment.tolist(), table.prim.tolist(), strict=True):
    if segment >= 0:
      names[segment] = paths[prim]
  return names


def _mjcf(path: Path, view: Camera | None) -> sight.Sight:
  """What the camera of an MJCF model sees."""
  import mujoco
  import mujoco_warp as mjw
  import raywarp.integrations.mujoco as adapter
  from raywarp.viewer.scenes import mjcf_views

  model = mujoco.MjModel.from_xml_path(str(path))
  data = mujoco.MjData(model)
  mujoco.mj_forward(model, data)
  with wp.ScopedDevice(None):
    m, d = mjw.put_model(model), mjw.put_data(model, data)
    gpu = adapter.scene(model, m, d)
  names = [str(k) for k in range(model.ngeom)]
  return sight.look(gpu, d, view, None, names, np.eye(4), sight.plain(mjcf_views(model, data)[0]))


if __name__ == "__main__":
  main(*sys.argv[1:])
