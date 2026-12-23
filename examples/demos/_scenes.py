"""The demos' scenes, downloaded on first use from the public assets bucket into the cache directory
(`<cache>/benchmarks/<release>/`), every file checked against its sha256.

  franka    MuJoCo Menagerie's MJX Panda pick scene with three cubes (MJCF; Apache-2.0)
  showcase  raywarp's showcase room: a furnished room, a window, a robot (`.rayw`)
  sponza    Intel's New Sponza, the full scene (`.rayw`; CC-BY 4.0, Intel Corporation)

`tools/release/benchmark_scenes.py` publishes the files."""

from __future__ import annotations

import json
import os
import tarfile
from pathlib import Path
from typing import Final

# The scene files on the remote, by scene name.
FILES: Final = {"franka": "franka.tar", "showcase": "showcase.rayw", "sponza": "sponza.rayw"}
# The MJCF model inside franka.tar.
FRANKA_XML: Final = "franka/scene.xml"
# Each scene's camera: {scene: [eye, target, fovy]} (world units, degrees).
CAMERAS: Final = "cameras.json"
# The public bucket of the scenes (tools/prebuilt/buckets.env's ASSETS_BUCKET), and a mirror of it.
ASSETS_BUCKET: Final = "blanchon/raywarp-assets"
# The folder of the published scene files.
SCENES_RELEASE: Final = "v1-c3"
URL_ENV: Final = "RAYWARP_BENCHMARKS_URL"


def scene_file(name: str) -> tuple[Path, tuple[tuple[float, float, float], tuple[float, float, float], float]]:
  """The local scene file of `name`, downloaded (and unpacked) on first use, and
  its camera (eye, target, fovy).

  Raises:
    RuntimeError: caching is off, or the file could not be fetched.
  """
  from raywarp.cache import store
  from raywarp.cache.paths import cache_dir

  root = cache_dir()
  if root is None:
    raise RuntimeError("caching is off (RAYWARP_CACHE_DIR is empty): the scenes need a cache directory")
  remote = os.environ.get(URL_ENV) or store.bucket_url(ASSETS_BUCKET)
  local, url = root / "benchmarks" / SCENES_RELEASE, f"{remote.rstrip('/')}/benchmarks/{SCENES_RELEASE}"
  rel = FILES[name]
  failed = store.fetch(local, url, store.listing(local, url, None), [rel, CAMERAS])
  if failed:
    raise RuntimeError(f"scene {name}: {next(iter(failed.values()))}")
  eye, target, fovy = json.loads((local / CAMERAS).read_text())[name]
  view = ((float(eye[0]), float(eye[1]), float(eye[2])), (float(target[0]), float(target[1]), float(target[2])), float(fovy))
  if rel.endswith(".tar"):
    path = local / FRANKA_XML
    if not path.is_file():
      with tarfile.open(local / rel) as tar:
        tar.extractall(local, filter="data")
    return path, view
  return local / rel, view
