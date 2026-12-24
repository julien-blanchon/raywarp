"""Settings that compile alike share one kernel, a declared field compiles in what it needs, and the
keys of programs hold across processes."""

from __future__ import annotations

from collections.abc import Mapping

import mujoco
import mujoco_warp as mjw
import numpy as np
import pytest
import warp as wp

import raywarp as rw
import raywarp.integrations.mujoco
from raywarp.core.pipeline.gpu_scene.gpu_scene import GpuScene

XML = """
<mujoco>
  <worldbody>
    <light pos="0 0 3" dir="0 0 -1" castshadow="true"/>
    <light pos="1 0 3" dir="0 0 -1" castshadow="true"/>
    <geom type="plane" size="3 3 0.1" rgba="0.7 0.7 0.7 1"/>
    <geom type="sphere" pos="0 0 0.5" size="0.5" rgba="0.8 0.3 0.2 1"/>
    <camera name="cam" pos="0 -3 1.2" xyaxes="1 0 0 0 0.35 1"/>
    <camera name="cam2" pos="0 3 1.2" xyaxes="-1 0 0 0 0.35 1"/>
  </worldbody>
</mujoco>
"""
SHADED = {"performance.traversal": "software", "lighting.light_grid": False}
DEPTH = {**SHADED, "outputs": rw.Outputs.of("depth", "seg")}
# The richest base: every effect on, so that each field has code to switch.
_RICH = {
  **SHADED,
  "lighting.area_lights": "ltc",
  "shadows.max_casters": 1,
  "transparency.enabled": True,
  "reflections.enabled": True,
  "reflections.shadows": "sun",
  "outputs": rw.Outputs.of("depth", "seg", "hdr", "normal", rgb=rw.settings.ColorOutput(alpha=True)),
}
# Groups of settings (with resolution and cameras) that compile the same kernel.
EQUIVALENT = {
  "resolution / cameras": [(SHADED, (24, 16), ["cam"]), (SHADED, (32, 24), ["cam"]), (SHADED, (24, 16), ["cam", "cam2"])],
  "shadows off": [
    ({**SHADED, "shadows.enabled": False}, None, None),
    ({**SHADED, "shadows.enabled": False, "shadows.samples": 4, "shadows.max_casters": 1}, None, None),
  ],
  "no transparency": [
    ({**SHADED, "transparency.enabled": False, "transparency.max_layers": 2}, None, None),
    ({**SHADED, "transparency.enabled": False, "transparency.max_layers": 8}, None, None),
  ],
  "budget >= lights": [
    ({**SHADED, "shadows.max_casters": None}, None, None),
    ({**SHADED, "shadows.max_casters": 2}, None, None),
    ({**SHADED, "shadows.max_casters": 8}, None, None),
  ],
  "tone mapper": [({**SHADED, "post.tone_mapper": t}, None, None) for t in ("pbr_neutral", "aces", "clamp", "aces_rtx")],
  "unlit": [
    ({**_RICH, "surfaces.shading": "unlit", "shadows.samples": s, "shadows.max_casters": c}, None, None)
    for s, c in ((1, 4), (4, 4), (4, None))
  ],
  "depth / seg only": [
    (DEPTH, None, None),
    (
      {**DEPTH, "reflections.enabled": False, "shadows.samples": 4, "lighting.area_lights": "ltc"},
      None,
      None,
    ),
    (
      {
        **DEPTH,
        "shadows.enabled": False,
        "lighting.light_grid": True,
        "transparency.enabled": True,
      },
      None,
      None,
    ),
  ],
}


def _renderer(
  scene: GpuScene[mjw.Data], settings: Mapping[str, object], res: tuple[int, int] | None, cams: list[str] | None
) -> rw.Renderer:
  """A CPU renderer of the scene (nothing rendered: Features only)."""
  return rw.Renderer(
    scene,
    nworld=1,
    cameras=cams or ["cam"],
    resolution=res or (24, 16),
    settings=rw.RenderSettings().replace(**settings),
  )


@pytest.fixture(scope="module")
def mj_model() -> mujoco.MjModel:
  """The test model."""
  return mujoco.MjModel.from_xml_string(XML)


@pytest.fixture(scope="module")
def mj_scene(mj_model: mujoco.MjModel) -> GpuScene[mjw.Data]:
  """The test scene on the CPU."""
  with wp.ScopedDevice("cpu"):
    return rw.integrations.mujoco.scene(mj_model, mjw.put_model(mj_model))


@pytest.fixture(scope="module")
def mj_data(mj_model: mujoco.MjModel) -> mjw.Data:
  """The simulator state of the test scene (one world, on the CPU)."""
  mjd = mujoco.MjData(mj_model)
  mujoco.mj_forward(mj_model, mjd)
  with wp.ScopedDevice("cpu"):
    return mjw.put_data(mj_model, mjd, nworld=1)


@pytest.mark.parametrize("group", list(EQUIVALENT))
def test_equivalent_settings_share_one_kernel(mj_scene: GpuScene[mjw.Data], group: str) -> None:
  """Each group resolves to one canonical Features."""
  with wp.ScopedDevice("cpu"):
    features = [_renderer(mj_scene, *v).features for v in EQUIVALENT[group]]
  assert all(f == features[0] for f in features), group


def test_depth_only_render_unchanged_by_shading_settings(mj_scene: GpuScene[mjw.Data], mj_data: mjw.Data) -> None:
  """The collapsed shading fields do not change a depth / segmentation render."""
  out = []
  with wp.ScopedDevice("cpu"):
    for settings, res, cams in EQUIVALENT["depth / seg only"]:
      r = _renderer(mj_scene, settings, res, cams)
      o = r.render(mj_data)
      assert o.depth is not None and o.seg is not None
      out.append((o.depth.numpy().copy(), o.seg.numpy().copy()))
  for depth, seg in out[1:]:
    np.testing.assert_array_equal(depth, out[0][0])
    np.testing.assert_array_equal(seg, out[0][1])


def test_light_grid_without_lights_is_not_built() -> None:
  """OptiX refuses a launch over zero lights."""
  xml = "\n".join(line for line in XML.splitlines() if "<light" not in line)
  mjm = mujoco.MjModel.from_xml_string(xml)
  mjd = mujoco.MjData(mjm)
  mujoco.mj_forward(mjm, mjd)
  with wp.ScopedDevice("cpu"):
    scene = rw.integrations.mujoco.scene(mjm, mjw.put_model(mjm))
    r = _renderer(scene, {**SHADED, "lighting.light_grid": True}, None, None)
    assert r.scene.nlight == 0 and not r.features.culling
    r.render(mjw.put_data(mjm, mjd, nworld=1))
    assert r._baked.grid is None


# A per-world field and the feature it compiles in on a scene that does not use it otherwise.
_DECLARED = [
  (rw.PerWorld(env=["fog.range"]), "fog"),
  (rw.PerWorld(light=["type"]), "has_spot"),
  (rw.PerWorld(light=["radius"]), "sun_disc"),
  (rw.PerWorld(light=["shape"]), "area_lights"),
  (rw.PerWorld(material=["shading"]), "clearcoat"),
  (rw.PerWorld(material=["base_diffuse_roughness"]), "diffuse_roughness"),
  (rw.PerWorld(material=["coat_weight"]), "coat_layer"),
  (rw.PerWorld(material=["coat_ior"]), "coat_layer"),
  (rw.PerWorld(material=["fuzz"]), "fuzz"),
  (rw.PerWorld(material=["fuzz_color"]), "fuzz"),
  (rw.PerWorld(material=["specular_anisotropy"]), "specular_anisotropy"),
  (rw.PerWorld(material=["specular_weight"]), "specular_weight"),
  (rw.PerWorld(material=["tex_variation"]), "base_color_map"),
  (rw.PerWorld(material=["texture"]), "orm_map"),
  (rw.PerWorld(material=["uv_world"]), "world_uv"),
]


@pytest.fixture(scope="module")
def plain_scene() -> GpuScene[None]:
  """A box of one material, a plain grey image and a normal map, under a point light."""
  b = rw.SceneBuilder()
  grey = b.add_texture(np.full((4, 4, 4), 128, np.uint8))
  bumps = b.add_texture(np.random.default_rng(0).integers(100, 156, (4, 4, 4), np.uint8))
  material = rw.Material().with_texture(rw.scene.Slot.BASE_COLOR, rw.scene.TextureRef(grey))
  material = material.with_texture(rw.scene.Slot.GEOMETRY_NORMAL, rw.scene.TextureRef(bumps))
  b.add_instance("box", size=(1.0, 1.0, 1.0), material=b.add_material(material))
  b.add_light(rw.Light.point((0.0, 0.0, 3.0), intensity=80.0))
  return rw.upload(b.build(), "cpu")


@pytest.mark.parametrize(
  ("declared", "feature"), _DECLARED, ids=lambda value: value if isinstance(value, str) else value.fields()[0]
)
def test_a_declared_field_turns_its_feature_on(
  plain_scene: GpuScene[None], declared: rw.PerWorld, feature: str, monkeypatch: pytest.MonkeyPatch
) -> None:
  """Without it, values written to the field's table would change nothing."""
  monkeypatch.setattr(rw.Renderer, "_start_compiles", lambda self: None)  # Features only
  settings = rw.RenderSettings().replace(**{**SHADED, "shadows.samples": 2})

  def on(per_world: rw.PerWorld | None) -> bool:
    cameras = [rw.CameraSpec()]
    r = rw.Renderer(plain_scene, nworld=2, cameras=cameras, resolution=(24, 16), settings=settings, per_world=per_world)
    return getattr(r.features, feature)

  assert not on(None)
  assert on(declared)


# Prints the module ids a software frame of the test scene loads (`warmup.first_frame`) and the
# PTX key of an OptiX program: one JSON line after "IDENTITY " (Warp logs too).
_IDENTITY_SCRIPT = """
import json, sys
sys.path[:0] = ["tests", "tests/unit"]
import mujoco, mujoco_warp as mjw, warp as wp, raywarp as rw, raywarp.integrations.mujoco
from test_canonical_features import XML, _RICH
from raywarp.core.pipeline import warmup
from raywarp.core.trace.software_backend import SoftwareBackend
from raywarp.core.trace.optix import ptx
from raywarp.core.trace.optix.device.thin_fast_programs import FAST_PBR_TEX, FastPrograms
m = mujoco.MjModel.from_xml_string(XML)
with wp.ScopedDevice("cpu"):
  scene = rw.integrations.mujoco.scene(m, mjw.put_model(m))
  r = rw.Renderer(scene, nworld=2, cameras=["cam"], resolution=(24, 16), settings=rw.RenderSettings().replace(**_RICH))
  ids = sorted(module.get_module_identifier() for module in warmup.first_frame(r.context(), SoftwareBackend))
key = ptx.key(FastPrograms(FAST_PBR_TEX).define())
print("IDENTITY " + json.dumps({"modules": ids, "ptx": key}))
"""


@pytest.mark.slow  # two fresh processes importing raywarp and hashing a rich frame's modules (~6 s each)
def test_module_ids_and_ptx_keys_hold_across_processes() -> None:
  """Another string-hash seed gives the same keys: a process uses what another one cached."""
  import json
  import os
  import subprocess
  import sys
  from pathlib import Path

  root = Path(__file__).resolve().parents[2]
  out = []
  for seed in ("1", "2"):
    env = {**os.environ, "PYTHONHASHSEED": seed, "PYTHONPATH": str(root)}
    run = subprocess.run(
      [sys.executable, "-c", _IDENTITY_SCRIPT], cwd=root, env=env, capture_output=True, text=True, check=True
    )
    (line,) = [s for s in run.stdout.splitlines() if s.startswith("IDENTITY ")]
    # raw_decode: a background warm-up's "Module ... load" message may follow on the same line.
    out.append(json.JSONDecoder().raw_decode(line.removeprefix("IDENTITY "))[0])
  assert len(out[0]["modules"]) > 10
  assert out[0] == out[1]
